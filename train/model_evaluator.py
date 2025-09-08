import logging
import time
import pandas as pd
import os
from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame
from autogluon.timeseries.metrics import TimeSeriesScorer, check_get_evaluation_metric # 引入 check_get_evaluation_metric
from sklearn.metrics import mean_absolute_error
from typing import List, Dict, Union, Optional, Any
import numpy as np   # ← NEW for exp / cumprod
import json 
import re
from probability_calibrator import CalibratorRegistry
from typing import Optional
ITEM_ID_COL = "item_id"
TIMESTAMP_COL = "timestamp"

# === 构造时间特征（兼容 Series / DatetimeIndex） ===
def _build_time_features(ts_like: Union[pd.Series, pd.DatetimeIndex, list, np.ndarray]) -> pd.DataFrame:
    """
    与训练侧一致：统一先转为 tz-naive 的 DatetimeIndex，避免 .dt 可空整数链路引起全 NaN。
    """
    idx = pd.DatetimeIndex(pd.to_datetime(ts_like, utc=True, errors="coerce")).tz_convert(None)
    hours = idx.hour
    minutes = idx.minute
    dows = idx.dayofweek

    minute_total = hours * 60 + minutes
    minute_sin = np.sin(2 * np.pi * (minute_total.astype("float64") / 1440.0))
    minute_cos = np.cos(2 * np.pi * (minute_total.astype("float64") / 1440.0))
    dow_sin = np.sin(2 * np.pi * (dows.astype("float64") / 7.0))
    dow_cos = np.cos(2 * np.pi * (dows.astype("float64") / 7.0))

    return pd.DataFrame(
        {"minute_sin": minute_sin, "minute_cos": minute_cos, "dow_sin": dow_sin, "dow_cos": dow_cos},
        index=idx,
    ).astype("float64")

# === NEW: 若测试集中的时间协变量全为缺失，则按索引就地重建 ===
def _ensure_time_covariates_inplace(tsdf: TimeSeriesDataFrame, need_cols: Optional[List[str]]):
    if not isinstance(tsdf, TimeSeriesDataFrame):
        return
    need_cols = list(need_cols or [])
    time_cols = [c for c in ["minute_sin", "minute_cos", "dow_sin", "dow_cos"] if c in need_cols]
    if not time_cols:
        return
    had_all = all(c in tsdf.columns for c in time_cols)
    all_missing = had_all and all(tsdf[c].isna().all() for c in time_cols)
    if (not had_all) or all_missing:
        idx_ts = tsdf.index.get_level_values(TIMESTAMP_COL)
        tf = _build_time_features(idx_ts)
        for c in time_cols:
            tsdf[c] = pd.to_numeric(tf[c].reindex(idx_ts).values, errors="coerce").astype("float64")
        logging.warning("[cov-fix] rebuilt time covariates in test_data: %s", time_cols)
# === NEW: 针对“单个窗口”的未来协变量拼装（只含预测期 1..H） ===
def _compose_future_known_cov(
    predictor: TimeSeriesPredictor,
    hist_slice: TimeSeriesDataFrame,
    full_test: TimeSeriesDataFrame,
    provided_known_covariates: Optional[TimeSeriesDataFrame] = None,
) -> Optional[TimeSeriesDataFrame]:
    """返回当前 hist_slice 对应未来 horizon 的 known_covariates（TSDF）。
       优先从 provided_known_covariates / full_test 取列；缺失的时间特征和 horizon_id 动态生成。"""
    if not predictor.known_covariates_names:
        # 无需已知协变量
        return None
    # 1) 未来 (item_id, timestamp) 模板
    fut_df = predictor.make_future_data_frame(hist_slice)  # pandas.DataFrame with item_id,timestamp
    fut_idx = pd.MultiIndex.from_arrays(
        [fut_df[ITEM_ID_COL], fut_df[TIMESTAMP_COL]],
        names=[ITEM_ID_COL, TIMESTAMP_COL],
    )
    # 部分外部传入的 TSDF 可能有无名层；这里强制一致
    if provided_known_covariates is not None and isinstance(provided_known_covariates.index, pd.MultiIndex):
        provided_known_covariates.index = provided_known_covariates.index.set_names([ITEM_ID_COL, TIMESTAMP_COL])
    if isinstance(full_test.index, pd.MultiIndex):
        full_test.index = full_test.index.set_names([ITEM_ID_COL, TIMESTAMP_COL])
    cov_pd = pd.DataFrame(index=fut_idx)
    need_cols = list(predictor.known_covariates_names)

    # 2) 先从 provided_known_covariates / full_test 里“重索引”拿值
    def _try_reindex(src: Optional[TimeSeriesDataFrame], col: str) -> Optional[pd.Series]:
        if src is None or col not in getattr(src, "columns", []):
            return None
        try:
            s = src[col]
            s.index = s.index.set_names([ITEM_ID_COL, TIMESTAMP_COL])
            return s.reindex(fut_idx)
        except Exception:
            return None

    for c in need_cols:
        s = _try_reindex(provided_known_covariates, c)
        if s is None and c in full_test.columns:
            s = _try_reindex(full_test, c)
        if s is not None:
            cov_pd[c] = s.values

    # 3) 生成时间特征（若在 need_cols 中但前面没补到）
    #    —— 对“未来 timestamp”逐列计算并按顺序对齐
    tf = _build_time_features(fut_idx.get_level_values(TIMESTAMP_COL))
    ts_only = fut_idx.get_level_values(TIMESTAMP_COL)
    for c in ["minute_sin", "minute_cos", "dow_sin", "dow_cos"]:
        if c in need_cols and c not in cov_pd.columns:
            cov_pd[c] = tf[c].reindex(ts_only).values

    # 4) 生成 horizon_id（每个 item_id 从 1..H）
    if "horizon_id" in need_cols and "horizon_id" not in cov_pd.columns:
        h = fut_df.groupby(ITEM_ID_COL).cumcount().values + 1
        cov_pd["horizon_id"] = h.astype("int16")

    # 5) 兜底：仍缺的列用 0.0 填充，并统一转数值 float64（更稳妥）
    for c in need_cols:
        if c not in cov_pd.columns:
            logging.warning(f"[known_cov] column '{c}' missing for future horizon — filled with 0.")
            cov_pd[c] = 0.0
        cov_pd[c] = pd.to_numeric(cov_pd[c], errors="coerce").astype("float64")
    # 6) 诊断
    try:
        na_rate = cov_pd[need_cols].isna().mean().to_dict()
        if any(float(v) > 0 for v in na_rate.values()):
            logging.warning("[known_cov:fut] missing_rate=%s", na_rate)
        else:
            logging.debug("[known_cov:fut] all good; future_rows=%d", len(cov_pd))
    except Exception:
        pass
    cov_pd = cov_pd.reset_index()
    return TimeSeriesDataFrame.from_data_frame(
        cov_pd, id_column=ITEM_ID_COL, timestamp_column=TIMESTAMP_COL
    )

class ModelEvaluator:
    def __init__(self,
                 scaler_stats: dict[str, dict] | None = None,
                 prob_calibrator_name_tpl: Optional[str] = None,
                 value_calibrator_name_tpl: Optional[str] = None,
                 calibrator_clip: bool = True,
                 prob_calibrator_pkl_path: Optional[str] = None,
                 value_calibrator_pkl_path: Optional[str] = None):
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            self.logger.addHandler(ch)
        self.logger.propagate = False
        self.logger.setLevel(logging.INFO)
        self.logger.info("ModelEvaluator initialized.")
        # 用于反缩放 target（μ, σ）——若未传则保持 None
        self._scaler_stats_cache = scaler_stats
        # NEW: 分离的校准模板
        self._prob_calib_tpl: Optional[str]  = prob_calibrator_name_tpl      # 仅用于概率校准指标
        self._value_calib_tpl: Optional[str] = value_calibrator_name_tpl     # 仅用于值域校准
        self._calib_clip: bool = bool(calibrator_clip)
        # NEW: 对应模板所指向的 pkl 路径（用于批量注册别名）
        self._prob_calib_pkl: Optional[str]  = prob_calibrator_pkl_path
        self._value_calib_pkl: Optional[str] = value_calibrator_pkl_path
        # NEW: 防重复注册缓存：键为 (tpl, safe_model)
        self._alias_reg_cache: set[tuple[str, str]] = set()
    # === NEW: 与训练端一致的“安全模型键”与模板格式化 ===
    @staticmethod
    def _safe_model_key(model_name: str) -> str:
        """把训练端用于落盘/注册的模型名规范（/ 和 \ → _）复用到评估端。"""
        return str(model_name).replace("/", "_").replace("\\", "_")

    def _format_calib_key(self, tpl: Optional[str], model_name: str, h: Optional[int] = None) -> Optional[str]:
        """统一在一个地方组装校准器查找键；tpl 可含 {model} 与可选 {h}。"""
        if tpl is None:
            return None
        safe = self._safe_model_key(model_name)
        try:
            if "{h" in tpl:
                return tpl.format(model=safe, h=h)
            return tpl.format(model=safe)
        except Exception:
            # 容错：tpl 有占位但 format 失败时返回原 tpl（随后 apply 将回退恒等映射）
            return tpl
    # === NEW: 基于模板为指定模型（可含 {h}）批量注册别名 ===
    def _register_aliases_for_template(
        self,
        tpl: Optional[str],
        model_name: str,
        H: int,
        pkl_path: Optional[str],
    ) -> int:
        """
        将形如 'pcal_low_f1_8m__{model}' 或 'affine_low_{model}_h{h}' 的模板，
        展开为具体名称并通过 CalibratorRegistry.register_pickle 绑定到 pkl_path。
        返回本次新增注册的数量。
        """
        if not tpl or not pkl_path:
            return 0
        safe = self._safe_model_key(model_name)
        cache_key = (tpl, safe)
        # 若此前已为该 (tpl, model) 注册过，直接跳过
        if cache_key in self._alias_reg_cache:
            return 0
        if not isinstance(H, (int, np.integer)) or H <= 0:
            H = 1
        added = 0
        try:
            if not os.path.isfile(str(pkl_path)):
                self.logger.warning("[calib] pkl not found: %s (will try register anyway)", pkl_path)
  
            if "{h" in tpl:
                for h in range(1, int(H) + 1):
                    try:
                        name = tpl.format(model=safe, h=h)
                    except Exception:
                        # 模板 format 失败时跳过该 h
                        continue
                    if not CalibratorRegistry.is_registered(name):
                        CalibratorRegistry.register_pickle(name, pkl_path)
                        added += 1
            else:
                name = tpl.format(model=safe)
                if not CalibratorRegistry.is_registered(name):
                    CalibratorRegistry.register_pickle(name, pkl_path)
                    added += 1
            if added > 0:
                self.logger.info("[calib] registered %d alias(es) for template='%s', model='%s'", added, tpl, safe)
            self._alias_reg_cache.add(cache_key)
        except Exception as e:
            self.logger.warning("[calib] alias registration failed: tpl=%s model=%s: %s", tpl, model_name, e)
        return added

    # === NEW: 统一入口：确保当前模型需要的别名已注册 ===
    def _ensure_calibrator_aliases_registered(self, model_name: str, H: int) -> None:
        try:
            if self._prob_calib_tpl and self._prob_calib_pkl:
                self._register_aliases_for_template(self._prob_calib_tpl, model_name, H, self._prob_calib_pkl)
            if self._value_calib_tpl and self._value_calib_pkl:
                self._register_aliases_for_template(self._value_calib_tpl, model_name, H, self._value_calib_pkl)
        except Exception as e:
            self.logger.debug("[calib] ensure aliases failed (ignored): %s", e)
    # === NEW: 原地计算「未校准胜率」与校准概率并给出概率校准指标 ===
    def _compute_prob_calib_metrics(
        self,
        preds: TimeSeriesDataFrame,
        test_data: TimeSeriesDataFrame,
        target_col: str,
        model_name: str,
        beta_k: float = 2.0,
        n_bins: int = 15,
    ) -> Optional[Dict[str, float]]:
        """
        以窗口内点预测与真值计算：
          · p_raw : 由误差/相邻真实差 的 logistic→β-平滑得到的“未校准胜率”
          · p_cal : 通过 CalibratorRegistry（按模板 self._calib_tpl）获得的校准概率
        并返回 Brier / LogLoss / ECE（三项 raw & cal）。
        """
        try:
            if preds is None or preds.empty:
                return None
            col = _pick_point_forecast_column(preds)
            # 对齐预测与真值（未来段）
            y_hat = preds[col]
            y_true_full = test_data[[target_col]][target_col]
            y_true = y_true_full.reindex(y_hat.index)
            # 相邻真实差（用全量的 shift 再与 y_hat 索引对齐）
            y_true_prev = (
                y_true_full.groupby(level=ITEM_ID_COL).shift(1).reindex(y_hat.index)
            )
            df = pd.DataFrame({"yhat": y_hat, "ytrue": y_true, "yprev": y_true_prev}).dropna()
            if df.empty:
                return None
            # 未校准胜率：rr → logistic → β-平滑
            err = (df["yhat"] - df["ytrue"]).abs().astype("float64")
            base = (df["ytrue"] - df["yprev"]).abs().astype("float64")
            base = base.replace(0.0, 1e-9)
            rr = (err / base).clip(lower=1e-3, upper=100.0)
            p_logit = 1.0 / (1.0 + np.exp(-(rr - 1.0) * 1.2))
            p_raw = (p_logit + beta_k) / (1.0 + 2.0 * beta_k)
            # OPTIONAL FIX: 命中=方向是否正确（sign 一致）
            y_hit = (df["yhat"].values > df["ytrue"].values).astype("float64")
            p_raw = p_raw.to_numpy(dtype="float64", copy=False)
            # —— 生成 horizon（1..H），以支持 {h} 模板 ——（改为位置计数，防止时间错配）
            df_idx = df.reset_index()
            h_arr = (df_idx.groupby(ITEM_ID_COL).cumcount() + 1).astype(int).values
            # —— 通过 CalibratorRegistry 做概率校准 ——
            if self._prob_calib_tpl:
                p_cal = np.empty_like(p_raw)
                if "{h" in self._prob_calib_tpl:
                    for i, (pr, h) in enumerate(zip(p_raw, h_arr)):
                        name = self._format_calib_key(self._prob_calib_tpl, model_name, int(h))
                        try:
                            p_cal[i] = CalibratorRegistry.apply(name, p_raw=float(pr), x=float(pr), clip=self._calib_clip, h=int(h))
                        except Exception:
                            p_cal[i] = float(pr)
                else:
                    name = self._format_calib_key(self._prob_calib_tpl, model_name)
                    for i, pr in enumerate(p_raw):
                        try:
                            p_cal[i] = CalibratorRegistry.apply(name, p_raw=float(pr), x=float(pr), clip=self._calib_clip)
                        except Exception:
                            p_cal[i] = float(pr)
            else:
                p_cal = p_raw.copy()
            # —— 指标：Brier / LogLoss / ECE（raw & cal） ——
            def _brier(p, y):
                return float(np.mean((p - y) ** 2))
            def _logloss(p, y, eps: float = 1e-12):
                p = np.clip(p, eps, 1.0 - eps)
                return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
            def _ece(p, y, bins: int = n_bins):
                edges = np.linspace(0.0, 1.0, bins + 1)
                ece = 0.0
                n = len(p)
                for i in range(bins):
                    m = (p >= edges[i]) & (p < edges[i + 1]) if i < bins - 1 else (p >= edges[i]) & (p <= edges[i + 1])
                    if not np.any(m):
                        continue
                    acc = float(np.mean(y[m]))
                    conf = float(np.mean(p[m]))
                    ece += (np.sum(m) / n) * abs(acc - conf)
                return float(ece)
            metrics = {
                "Brier_raw": _brier(p_raw, y_hit),
                "Brier_cal": _brier(p_cal, y_hit),
                "LogLoss_raw": _logloss(p_raw, y_hit),
                "LogLoss_cal": _logloss(p_cal, y_hit),
                "ECE_raw": _ece(p_raw, y_hit, n_bins),
                "ECE_cal": _ece(p_cal, y_hit, n_bins),
            }
            return metrics
        except Exception as e:
            self.logger.debug("[prob-calib] metric computation failed: %s", e)
            return None
    def load_predictor(self, predictor_path: str) -> Optional[TimeSeriesPredictor]:
        """
        从指定路径加载已训练的 TimeSeriesPredictor。
        """
        try:
            predictor = TimeSeriesPredictor.load(predictor_path)
            self.logger.info(f"Predictor loaded successfully from '{predictor_path}'.")
            self.logger.info(f"  Target: {predictor.target}")
            self.logger.info(f"  Prediction Length: {predictor.prediction_length}")
            self.logger.info(f"  Eval Metric: {predictor.eval_metric}") # predictor.eval_metric 是 TimeSeriesScorer 对象
            if predictor.known_covariates_names:
                self.logger.info(f"  Known Covariates Used: {predictor.known_covariates_names}")
            return predictor
        except Exception as e:
            self.logger.error(f"Failed to load predictor from '{predictor_path}': {e}", exc_info=True)
            return None

    # NEW: 将“值域校准器”应用到预测的点预测列（支持 horizon 维度）
    def _apply_value_calibration_to_tsdf(self,
                                         preds: TimeSeriesDataFrame,
                                         model_name: str) -> TimeSeriesDataFrame:
        """
        若设置了 self._value_calib_tpl，则把 preds 的“点预测列”（mean/0.5/median…）
        通过 CalibratorRegistry 映射到校准后的值；支持模板中的 {model} 与 {h}。
        - {model}: 用训练时保存校准器所用的“安全模型名”（把 / 和 \ 换成 _）
        - {h}:     预测 horizon（1..H）；若模板含 {h} 但对应名称未注册，则回退为原值
        """
        try:
            if not isinstance(preds, (pd.DataFrame, TimeSeriesDataFrame)) or self._value_calib_tpl is None:
                return preds
            col = _pick_point_forecast_column(preds)
            s = preds[col].copy()
            if s.empty:
                return preds
            # 计算每条预测的 horizon 序号 (1..H) —— 改为 cumcount()，防止时间错配
            df = s.reset_index()
            df["h"] = df.groupby(ITEM_ID_COL).cumcount() + 1
         
            # 逐行应用（CalibratorRegistry.apply 若未注册会原样返回）
            vals = []
            for v, h in zip(df[col].values, df["h"].values):
                # 支持带/不带 {h} 的模板；统一由 _format_calib_key 生成
                name = self._format_calib_key(self._value_calib_tpl, model_name, int(h))
                try:
                    # 值域校准：仅传 x=（若校准器名里含 {h}，我们已在 name 中编码了）
                    vv = CalibratorRegistry.apply(
                        name,
                        p_raw=float(v), x=float(v),
                        clip=self._calib_clip,
                        h=int(h),                  # 让校准器拿到 horizon，可用它的 h_focus 逻辑
                        # 可选把最小斜率透传下去（如果想强约束不“缩波动”）：
                        slope_min=getattr(self, "_value_min_slope", 1.0),
                    )
                except Exception:
                    vv = float(v)
                vals.append(vv)
            s_cal = pd.Series(vals,
                              index=pd.MultiIndex.from_arrays([df[ITEM_ID_COL].values, df[TIMESTAMP_COL].values],
                                                              names=[ITEM_ID_COL, TIMESTAMP_COL]),
                              name=col)
            preds_adj = preds.copy()
            preds_adj[col] = s_cal.reindex(preds_adj.index)
            # === NEW: 前后快照自检（统计 + 异常塌缩告警） ===
            try:
                before = s.values.astype(float)
                after  = s_cal.values.astype(float)
                def _stat(arr):
                    q = np.nanpercentile(arr, [0, 25, 50, 75, 100])
                    return {"mean": float(np.nanmean(arr)),
                            "std":  float(np.nanstd(arr)),
                            "min":  float(q[0]), "p25": float(q[1]),
                            "p50":  float(q[2]), "p75": float(q[3]), "max": float(q[4])}
                st_b, st_a = _stat(before), _stat(after)
                self.logger.info(
                    "[value-calib:snapshot] '%s' | col='%s' | before=%s -> after=%s",
                    self._value_calib_tpl, col, st_b, st_a
                )
                with np.errstate(all='ignore'):
                    ratio = (st_a["std"] / st_b["std"]) if st_b["std"] > 0 else np.nan
                near0 = float(np.mean(np.isfinite(after) & (np.abs(after) < 1e-10)))
                if (np.isfinite(ratio) and ratio < 0.1 and st_b["std"] > 0) or near0 > 0.8:
                    self.logger.warning(
                        "[value-calib:COLLAPSE?] std_after/std_before=%.4g, near-zero=%.1f%%  (template=%s)",
                        ratio if np.isfinite(ratio) else float("nan"),
                        near0 * 100.0, self._value_calib_tpl
                    )
            except Exception as _snap_e:
                self.logger.debug("[value-calib] snapshot failed: %s", _snap_e)

            self.logger.info("[calib] applied value-calibrator with template='%s' to column='%s'",
                             self._value_calib_tpl, col)
            return preds_adj
        except Exception as e:
            self.logger.warning("[calib] apply failed: %s — fallback to raw predictions.", e)
            return preds

    def evaluate_model(self,
                       predictor: TimeSeriesPredictor,
                       test_data: TimeSeriesDataFrame,
                       model: Optional[str] = None,
                       metrics_to_evaluate: Optional[List[Union[str, TimeSeriesScorer]]] = None,
                       use_cache: bool = True,
                       roll_windows: int =2,                        # ★ 必填：窗口数 ≥ 2
                       roll_step:   Optional[int] = None,        #   步长；默认 = prediction_length
                       restore_price_mae: bool = True,
                       row_wise_ref_price: Optional[pd.Series] = None,
                       known_covariates=None
                       ) -> Optional[tuple[Dict[str, float], pd.DataFrame]]:
        """
        使用 AutoGluon 的 evaluate 方法评估指定模型（或最佳模型）在测试数据上的性能。
        Args:
            predictor: 已加载或已训练的预测器对象。
            test_data: 测试数据。
            model: 要评估的特定模型的名称。如果为 None，则评估 predictor 的最佳模型。
            metrics_to_evaluate: 要计算的指标列表 (字符串或TimeSeriesScorer对象)。如果为None, 使用predictor.eval_metric。
            use_cache: 是否使用缓存的预测（如果存在）。设置为 False 以进行全新评估。
        Returns:
            包含评估指标的字典，如果评估失败则返回 None。
        """
        if predictor is None:
            self.logger.error("Predictor is None, cannot evaluate.")
            return None
        
        model_to_eval = model if model else predictor.model_best
        self._ensure_calibrator_aliases_registered(model_to_eval, predictor.prediction_length)
        # 检查模型是否存在
        available_models = [str(m) for m in predictor.model_names()]   # ← CHG
        if model_to_eval not in available_models:
            self.logger.error(f"Model '{model_to_eval}' not found in predictor. Available models: {available_models}")
            if model is None and predictor.model_best is None:
                self.logger.error("Predictor has no best model set (predictor.model_best is None). Cannot evaluate.")
            elif model is None :
                 self.logger.error(f"Predictor's best model '{predictor.model_best}' is not listed. Please check predictor state.")
            return None

        # ----------  参数合法性检查  (⑤-1) ----------
        if roll_windows < 2:
            raise ValueError("roll_windows must be ≥ 2 (单窗口逻辑已移除)")
        if roll_step   is not None and roll_step   < 1:
            raise ValueError("roll_step must be ≥ 1")
        ts_sorted = sorted(test_data.index.get_level_values(TIMESTAMP_COL).unique())
        self.logger.info(
            f"Evaluating model '{model_to_eval}' on test data "
            f"(shape={test_data.shape}), roll_windows={roll_windows}, "
            f"roll_step={roll_step}, use_cache={use_cache}..."
        )
        # 额外保障：若测试集里的时间协变量全为缺失，按索引重建
        try:
            _ensure_time_covariates_inplace(test_data, list(predictor.known_covariates_names or []))
        except Exception as _e:
            self.logger.debug("ensure_time_covariates_inplace failed: %s", _e)
        actual_metrics_to_request: Optional[List[Union[str, TimeSeriesScorer]]] = None
        if metrics_to_evaluate:
            if isinstance(metrics_to_evaluate, (str, TimeSeriesScorer)):
                actual_metrics_to_request = [metrics_to_evaluate]
            else: # Is a list
                actual_metrics_to_request = metrics_to_evaluate
        # 如果 metrics_to_evaluate 为 None, predictor.evaluate 默认使用其自身的 eval_metric

        try:

            # --------- 多窗口滚动评估 ---------
            H = predictor.prediction_length
            if roll_step is None:
                roll_step = H
            # FIX: 依据可用时间轴长度裁剪最大窗口数
            available = max(0, (len(ts_sorted) - H) // roll_step + 1)
            if roll_windows > available:
                self.logger.warning(
                    "roll_windows=%d 超过可用最大窗口数=%d，将下调为可用上限。",
                    roll_windows, available
                )
                roll_windows = available

            cutoffs = range(
                -H,                                          # 第 1 窗口末尾
                -(H * roll_windows) - 1,                     # 终点（含）
                -roll_step                                   # 负方向步进
            )
            all_scores = []
            mae_prices: list[float] = []
            last_window_df: pd.DataFrame | None = None
            # NEW: 聚合概率校准指标（窗口均值）
            prob_metrics_keys = ["Brier_raw","Brier_cal","LogLoss_raw","LogLoss_cal","ECE_raw","ECE_cal"]
            prob_metrics_accum: Dict[str, list[float]] = {k: [] for k in prob_metrics_keys}
            for idx, c in enumerate(cutoffs):
                assert isinstance(c, (int, np.integer)) and c <= -predictor.prediction_length, \
                    f"cutoff must be negative int ≤ -H, got {type(c)}:{c}"
                # --- ① 求当前窗口的时间截 ---
               
                cutoff_time = ts_sorted[c]          # 负索引

                hist_slice = test_data.loc[
                    test_data.index.get_level_values(TIMESTAMP_COL) <= cutoff_time
                ]

                # 注意：predictor.evaluate 的 cutoff 只能是负整数（相对末尾的偏移），
                # 不能传 Timestamp。这里传 int(c)；cutoff_time 仅用于切片/构造已知协变量。
                sc = predictor.evaluate(
                    test_data,
                    model=model_to_eval,
                    metrics=actual_metrics_to_request,
                    cutoff=int(c),     
                    display=False,
                    use_cache=use_cache,
                )
              
                all_scores.append(sc)
                mae_c, price_df_c = None, None   # ← 默认值，避免未定义
                # === 先拿预测（用于概率指标；也可复用到价格还原） ===
                # 优先使用入参 known_covariates（若提供了全量），否则从 test_data 推断并补齐时间特征 / horizon_id
                known_cov_fut = _compose_future_known_cov(
                    predictor=predictor,
                    hist_slice=hist_slice,
                    full_test=test_data,
                    provided_known_covariates=known_covariates,
                )
                preds_c = predictor.predict(
                    hist_slice,
                    model=model_to_eval,
                    use_cache=use_cache,
                    known_covariates=known_cov_fut,   # ← 只传“未来窗口”的协变量
                )
                # === 先计算概率校准指标（与价格还原解耦） ===
                probm = self._compute_prob_calib_metrics(
                    preds=preds_c, test_data=test_data,
                    target_col=predictor.target, model_name=model_to_eval,
                )
                if probm:
                    for k in prob_metrics_keys:
                        if k in probm and np.isfinite(probm[k]):
                            prob_metrics_accum[k].append(float(probm[k]))

                # ---- 价格-级 MAE（可选）----
                if restore_price_mae:
                    if self._value_calib_tpl:
                        preds_c = self._apply_value_calibration_to_tsdf(preds_c, model_to_eval)
                    mae_c, price_df_c = self.restore_price_and_mae(
                        logret_predictions=preds_c,
                        logret_actual=test_data[[predictor.target]],
                        ref_price_series=row_wise_ref_price,
                    )
                # ---------- 新增 · 过滤 + 日志 ----------
                if mae_c is None:
                    self.logger.info("window %d → MAE_price=None (skip)", idx)
                else:
                    # 若是数组/Series，只保留有效数
                    mae_vals = np.asarray(mae_c, dtype=float).ravel()
                    mae_vals = mae_vals[np.isfinite(mae_vals)]
                    if mae_vals.size == 0:
                        self.logger.info("window %d → MAE_price all-nan/inf (skip)", idx)
                    else:
                        mae_val = float(mae_vals.mean())
                        self.logger.info("window %d → MAE_price=%.6f", idx, mae_val)
                        mae_prices.append(mae_val)
                if idx == 0 and price_df_c is not None:   # 第一窗 = 最新窗
                    last_window_df = price_df_c

            # —— 指标宏平均 ——
            if not all_scores:
                self.logger.warning("No rolling windows produced by evaluate(); returning empty metrics.")
                return {}, last_window_df
            evaluation_metrics = {k: float(np.mean([d[k] for d in all_scores])) for k in all_scores[0]}

            if restore_price_mae:
                logging.info("Collected %d windows with valid MAE_price", len(mae_prices))
                if mae_prices:
                    evaluation_metrics["MAE_price"] = float(np.mean(mae_prices))
            # NEW: 汇总概率校准指标（窗口平均）
            for k, vs in prob_metrics_accum.items():
                if vs:
                    evaluation_metrics[k] = float(np.mean(vs))
            self.logger.info(
                f"\n--- Rolling-window ({roll_windows}×{roll_step}) "
                f"metrics for model '{model_to_eval}' ---"
            )
            for metric_name_key, value in evaluation_metrics.items():
                self.logger.info(f"  {metric_name_key}: {value:.4f}")
            if last_window_df is not None and not last_window_df.empty:
                self.logger.info(
                    "\n┌── Last-window (restored) 真价 vs 预测价 (前几行) ──\n"
                    f"{last_window_df.head(10)}\n└────────────────────────────"
                )

            return evaluation_metrics, last_window_df

        except Exception as e:
            self.logger.error(
                f"Error during model evaluation for model '{model_to_eval}', target '{predictor.target}': {e}",
                exc_info=True,
            )
            return None
        
    def get_leaderboard(self,
                        predictor: TimeSeriesPredictor,
                        data: TimeSeriesDataFrame,
                        silent_predictor_print: bool = True, # 控制 predictor.leaderboard 是否自己打印
                        use_cache: bool = True
                        ) -> Optional[pd.DataFrame]:
        """
        获取模型在给定数据上的排行榜（通过调用 predictor.leaderboard）。
        Args:
            silent_predictor_print: True 则禁止 predictor.leaderboard() 内部打印，由本logger处理。
            use_cache: 是否使用缓存的预测（如果存在）。设置为 False 以进行全新评估。
        """
        if predictor is None:
            self.logger.error("Predictor is None, cannot get leaderboard.")
            return None
        self.logger.info(f"Generating leaderboard for target '{predictor.target}' on data (shape: {data.shape}), use_cache={use_cache}...")
        try:
            leaderboard_df = predictor.leaderboard(data, silent=silent_predictor_print, use_cache=use_cache)
            if not silent_predictor_print: # 如果 predictor.leaderboard 已经打印，这里可以不重复打印
                pass
            else: # 如果 predictor.leaderboard 被设为 silent，我们用 logger 打印
                self.logger.info(f"\n--- Leaderboard for '{predictor.target}' (on provided data, use_cache={use_cache}) ---")
                with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
                    self.logger.info(f"\n{leaderboard_df}")
            return leaderboard_df
        except Exception as e:
            self.logger.error(f"Error generating leaderboard for target '{predictor.target}': {e}", exc_info=True)
            return None

    def get_per_model_comprehensive_scores(self,
                                           predictor: TimeSeriesPredictor,
                                           test_data: TimeSeriesDataFrame,
                                           metrics: Optional[List[Union[str, TimeSeriesScorer]]] = None,
                                           use_cache: bool = True,
                                           roll_windows: int =2,                      # ★ 必填：窗口数 ≥ 2
                                           roll_step:   Optional[int] = None,       # ← ★
                                           known_covariates=None
                                           ) -> Optional[pd.DataFrame]:
        """
        对 predictor 中的每个模型在 test_data 上使用 predictor.evaluate() 进行独立评估，
        并返回包含指定指标结果的 DataFrame。
        旨在为每个模型提供一次标准且全面的评估。
        Args:
            metrics: 要计算的指标列表 (字符串或TimeSeriesScorer对象)。如果为None, 默认包括 predictor.eval_metric 和 "MAE"。
            use_cache: 是否使用缓存的预测（如果存在）。设置为 False 以进行全新评估。
        """
        if predictor is None:
            self.logger.error("Predictor is None, cannot perform per-model comprehensive evaluation.")
            return None
        if test_data is None or test_data.empty:
            self.logger.error("Test data is None or empty, cannot perform per-model comprehensive evaluation.")
            return None

        model_names = [str(m) for m in predictor.model_names()] 
        if not model_names:
            self.logger.warning("No models found in the predictor.")
            return pd.DataFrame()
 
        # NEW: 预先为每个模型注册别名（含 {h} 的按 H 展开）
        H = predictor.prediction_length
        self.logger.info(
            f"Performing comprehensive per-model evaluation on test data (shape: {test_data.shape}) for {len(model_names)} models, use_cache={use_cache}..."
        )
        # 额外保障：若测试集里的时间协变量全为缺失，按索引重建
        try:
            _ensure_time_covariates_inplace(test_data, list(predictor.known_covariates_names or []))
        except Exception as _e:
            self.logger.debug("ensure_time_covariates_inplace failed: %s", _e)
        results_list = []
        
        metrics_to_request_final: List[Union[str, TimeSeriesScorer]] = []
        requested_metric_names_set = set()

        # 默认包含 predictor 的主评估指标
        primary_eval_metric_obj: TimeSeriesScorer = predictor.eval_metric
        metrics_to_request_final.append(primary_eval_metric_obj)
        requested_metric_names_set.add(primary_eval_metric_obj.name)

        # 如果用户指定了其他指标，也添加进来
        if metrics:
            temp_metrics_to_request = [metrics] if isinstance(metrics, (str, TimeSeriesScorer)) else metrics
            for m_req in temp_metrics_to_request:
                metric_name_to_check = m_req.name if isinstance(m_req, TimeSeriesScorer) else m_req
                if metric_name_to_check not in requested_metric_names_set:
                    # 验证字符串指标是否有效，并转换为 Scorer 对象（如果需要且适用）
                    try:
                        # check_get_evaluation_metric 会返回 Scorer 对象或在无效时抛出错误
                        actual_metric_obj = check_get_evaluation_metric(m_req, predictor.prediction_length, predictor.eval_metric.seasonal_period)
                        metrics_to_request_final.append(actual_metric_obj)
                        requested_metric_names_set.add(actual_metric_obj.name)
                    except ValueError:
                         self.logger.warning(f"Metric '{m_req}' is not a valid AutoGluon TimeSeries metric string or Scorer object. Skipping.")
        
        # 确保 MAE 被包含 (如果它不是主指标)
        if "MAE" not in requested_metric_names_set and primary_eval_metric_obj.name.upper() != "MAE":
             try:
                mae_scorer = check_get_evaluation_metric("MAE", predictor.prediction_length, predictor.eval_metric.seasonal_period)
                metrics_to_request_final.append(mae_scorer)
                requested_metric_names_set.add("MAE")
             except ValueError: # Should not happen for "MAE"
                pass

        self.logger.info(f"Metrics to be evaluated for each model: {[m.name for m in metrics_to_request_final]}")
        H = predictor.prediction_length
        roll_step_eff = roll_step if roll_step is not None else H
        ts_sorted = sorted(test_data.index.get_level_values(TIMESTAMP_COL).unique())
        # FIX: 预先计算可用窗口上限并裁剪
        available = max(0, (len(ts_sorted) - H) // roll_step_eff + 1)
        if roll_windows > available:
            self.logger.warning(
                "roll_windows=%d 超过可用最大窗口数=%d，将下调为可用上限。",
                roll_windows, available
            )
            roll_windows = available
        for model_name in model_names:
            # NEW: 确保别名就绪（只在首次命中时实际注册，之后走缓存）
            self._ensure_calibrator_aliases_registered(model_name, H)
            self.logger.info(f"Evaluating model for comprehensive scores: {model_name} (use_cache={use_cache})...")
            row: Dict[str, Any] = {"model": model_name}
            eval_start_time = time.time()
            try:

                # 使用 roll_step_eff（已确定的步长）
                cutoffs = range(-H,
                                -(H * roll_windows) - 1,
                                -roll_step_eff)
                win_scores = []
                for c in cutoffs:
                    assert isinstance(c, (int, np.integer)) and c <= -predictor.prediction_length, \
                        f"cutoff must be negative int ≤ -H, got {type(c)}:{c}"
                    cutoff_time = ts_sorted[c]
                    hist_slice  = test_data.loc[
                        test_data.index.get_level_values(TIMESTAMP_COL) <= cutoff_time
                    ]
                    # 为当前窗口构造未来协变量（1..H），用于 predict()
                    known_cov_fut = _compose_future_known_cov(
                        predictor=predictor,
                        hist_slice=hist_slice,
                        full_test=test_data,
                        provided_known_covariates=known_covariates,
                    )
       
                    sc = predictor.evaluate(
                        test_data,
                        model=model_name,
                        metrics=metrics_to_request_final,
                        cutoff=int(c),
                        display=False,
                        use_cache=use_cache,
                    )
                    win_scores.append(sc)
                    # === NEW: 用带未来协变量的 predict() 计算一个“手动 MAE（log-ret 级）”
                    # 说明：AG 的 evaluate() 不接受 known_covariates 参数，
                    # 若模型依赖 horizon-only 协变量（如 horizon_id），需要显式 predict。
                    try:
                        preds_c = predictor.predict(
                            hist_slice,
                            model=model_name,
                            known_covariates=known_cov_fut,
                            use_cache=use_cache,
                        )
                        # === 8 分钟极值 / 波动匹配指标（log-return 域，和价格单调等价） ===
                        col = _pick_point_forecast_column(preds_c)
                        yh_full = preds_c[col]
                        yt_full = test_data[[predictor.target]][predictor.target]
                        # 当前窗口未来 H 步的公共索引
                        yh = yh_full
                        yt = yt_full.reindex(yh.index)
                        good = yh.notna() & yt.notna()
                        if good.any():
                            yh = yh[good]; yt = yt[good]
                            # 为当前窗口生成 1..H 的 horizon 序号（逐 item）
                            hpos = (
                                yh.reset_index()
                                  .groupby(ITEM_ID_COL).cumcount().astype(int).values + 1
                            )
                            # 仅取前 8 步（不足 8 步则用可得的）
                            mask8 = hpos <= 8
                            if np.any(mask8):
                                yh8 = yh.iloc[mask8]
                                yt8 = yt.iloc[mask8]
                                # 累积 log-ret（等价于对价格相对变化取 log 后求前缀和）
                                ch_hat = yh8.groupby(level=ITEM_ID_COL, group_keys=False).cumsum()
                                ch_true = yt8.groupby(level=ITEM_ID_COL, group_keys=False).cumsum()
                                # 对每个 item 计算 8 分钟内的 max/min 误差
                                def _ext_err(s_hat: pd.Series, s_true: pd.Series):
                                    idx = s_hat.index.intersection(s_true.index)
                                    if len(idx) == 0:
                                        return np.nan, np.nan
                                    # 按 item 逐组
                                    max_ae, min_ae = [], []
                                    for _, sh in s_hat.loc[idx].groupby(level=ITEM_ID_COL):
                                        st = s_true.loc[sh.index]
                                        max_ae.append(abs(np.nanmax(sh.values) - np.nanmax(st.values)))
                                        min_ae.append(abs(np.nanmin(sh.values) - np.nanmin(st.values)))
                                    return (np.nanmean(max_ae), np.nanmean(min_ae))
                                max_ae, min_ae = _ext_err(ch_hat, ch_true)
                                if np.isfinite(max_ae):
                                    row.setdefault("EXT8_MAX_AE_sum", 0.0); row["EXT8_MAX_AE_sum"] += float(max_ae)
                                    row.setdefault("_ext8_n", 0); row["_ext8_n"] += 1
                                if np.isfinite(min_ae):
                                    row.setdefault("EXT8_MIN_AE_sum", 0.0); row["EXT8_MIN_AE_sum"] += float(min_ae)
                            # 8步 rolling-std 匹配
                            try:
                                win8 = 8
                                def _rstd8(s: pd.Series) -> pd.Series:
                                    return (s.groupby(level=ITEM_ID_COL, group_keys=False)
                                              .apply(lambda x: x.rolling(win8, min_periods=win8).std()))
                                rvh8 = _rstd8(yh); rvt8 = _rstd8(yt)
                                cmn = rvh8.index.intersection(rvt8.index)
                                if len(cmn) > 0:
                                    diff = rvh8.loc[cmn] - rvt8.loc[cmn]
                                    mse8 = float(np.nanmean((diff.values.astype(float))**2))
                                    if np.isfinite(mse8):
                                        row.setdefault("ROLLVOL8_MSE_sum", 0.0)
                                        row["ROLLVOL8_MSE_sum"] += mse8
                                        row.setdefault("_rv8_n", 0); row["_rv8_n"] += 1
                            except Exception:
                                pass
                        # 先记录概率校准指标（不依赖价格还原）
                        probm = self._compute_prob_calib_metrics(
                            preds=preds_c,
                            test_data=test_data,
                            target_col=predictor.target,
                            model_name=model_name,
                        )
                        if probm:
                            for k, v in probm.items():
                                if np.isfinite(v):
                                    row.setdefault(f"{k}_sum", 0.0)
                                    row[f"{k}_sum"] += float(v)
                                    row.setdefault(f"_{k}_n", 0)
                                    row[f"_{k}_n"] += 1
                        # NEW: 在 log-return 空间做“值域校准”（影响 MAE_manual / VOL_RATIO 等）
                        if self._value_calib_tpl:
                            preds_c = self._apply_value_calibration_to_tsdf(preds_c, model_name)
  
                        # 对齐同一索引后按点预测列计算 MAE（log-return 空间）
                        col = _pick_point_forecast_column(preds_c)
                        y_hat = preds_c[col]
                        y_true = test_data[[predictor.target]][predictor.target].reindex(y_hat.index)
                        good = y_true.notna() & y_hat.notna()
                        if good.any():
                            mae_manual = float(mean_absolute_error(y_true[good], y_hat[good]))
                            row.setdefault("MAE_manual", 0.0)
                            row["MAE_manual"] += mae_manual
                            row.setdefault("_mae_manual_n", 0)
                            row["_mae_manual_n"] += 1

                            # --- 波动性快检 ---
                            yh, yt = y_hat[good], y_true[good]
                            # 1) 波动比例（零方差保护 + 静音）
                            with np.errstate(all='ignore'):
                                std_hat = float(yh.abs().std())
                                std_true = float(yt.abs().std())
                                if std_true > 0 and np.isfinite(std_hat) and np.isfinite(std_true):
                                    row.setdefault("VOL_RATIO_sum", 0.0)
                                    row["VOL_RATIO_sum"] += (std_hat / std_true)
                                    row.setdefault("_vol_n", 0); row["_vol_n"] += 1
                            # 2) 绝对回报相关（零方差保护 + 静音）
                            try:
                                with np.errstate(all='ignore'):
                                    if std_hat > 0 and std_true > 0:
                                        corr = float(yh.abs().corr(yt.abs()))
                                    else:
                                        corr = float('nan')
                                if np.isfinite(corr):
                                    row.setdefault("ABSRET_CORR_sum", 0.0)
                                    row["ABSRET_CORR_sum"] += corr
                                    row.setdefault("_corr_n", 0); row["_corr_n"] += 1
                            except Exception:
                                pass
                            # 3) rolling 波动匹配（窗口=16，可按需调）
                            try:
                                win = 16
                                def _rollstd(s: pd.Series) -> pd.Series:
                                    # 每个 item 独立 rolling，避免多余索引层
                                    return (s.groupby(level=ITEM_ID_COL, group_keys=False)
                                              .apply(lambda x: x.rolling(win, min_periods=win).std()))
                                rv_hat = _rollstd(yh)
                                rv_true = _rollstd(yt)
                                common = rv_hat.index.intersection(rv_true.index)
                                if len(common) > 0:
                                    diff = rv_hat.loc[common] - rv_true.loc[common]
                                    mse = float(np.nanmean((diff.values.astype(float))**2))
                                    if np.isfinite(mse):
                                        row.setdefault("ROLLVOL_MSE_sum", 0.0)
                                        row["ROLLVOL_MSE_sum"] += mse
                                        row.setdefault("_rv_n", 0); row["_rv_n"] += 1
                            except Exception:
                                pass
                    except Exception:
                        pass
                if not win_scores:
                    self.logger.warning(f"No windows for model {model_name}; filling NaNs.")
                    model_scores_dict = {}
                else:
                    model_scores_dict = {k: float(np.mean([d[k] for d in win_scores])) for k in win_scores[0]}         

                eval_time = time.time() - eval_start_time
                row["eval_time_seconds"] = round(eval_time, 2)

                for metric_obj in metrics_to_request_final:
                    metric_key = metric_obj.name
                    if metric_key in model_scores_dict:
                        row[metric_key] = model_scores_dict[metric_key]
                    else:
                        self.logger.debug(f"Metric '{metric_key}' not found in evaluation results for model '{model_name}'. Available: {list(model_scores_dict.keys())}")
                        row[metric_key] = float('nan')
                        
            except Exception as e:
                eval_time = time.time() - eval_start_time
                self.logger.error(f"Error comprehensively evaluating model {model_name} (took {eval_time:.2f}s): {e}", exc_info=False)
                self.logger.debug(f"Traceback for {model_name} comprehensive evaluation failure:", exc_info=True)
                for metric_obj in metrics_to_request_final:
                    row[metric_obj.name] = float('nan')
                row["eval_time_seconds"] = round(eval_time, 2)
            
            # 平均化 MAE_manual / 波动性指标（若已收集）
            if "MAE_manual" in row and row.get("_mae_manual_n", 0) > 0:
                row["MAE_manual"] = row["MAE_manual"] / row["_mae_manual_n"]
                row.pop("_mae_manual_n", None)

            if row.get("_vol_n", 0) > 0:
                row["VOL_RATIO"] = row.pop("VOL_RATIO_sum") / row.pop("_vol_n")
            if row.get("_corr_n", 0) > 0:
                row["ABSRET_CORR"] = row.pop("ABSRET_CORR_sum") / row.pop("_corr_n")
            else:
                row.pop("ABSRET_CORR_sum", None)
            if row.get("_rv_n", 0) > 0:
                row["ROLLVOL_MSE"] = row.pop("ROLLVOL_MSE_sum") / row.pop("_rv_n")
            else:
                row.pop("ROLLVOL_MSE_sum", None)
            # NEW: 概率校准指标聚合（窗口平均）
            for k in ["Brier_raw","Brier_cal","LogLoss_raw","LogLoss_cal","ECE_raw","ECE_cal"]:
                n_key = f"_{k}_n"
                s_key = f"{k}_sum"
                if row.get(n_key, 0) > 0:
                    row[k] = row.pop(s_key) / row.pop(n_key)
                else:
                    row.pop(s_key, None)
            # NEW: 8 分钟极值 / 波动匹配聚合
            if row.get("_ext8_n", 0) > 0:
                row["EXT8_MAX_AE"] = row.pop("EXT8_MAX_AE_sum") / row.pop("_ext8_n")
                # 可能没有 min_ae（极少见），做保护
                if "EXT8_MIN_AE_sum" in row:
                    row["EXT8_MIN_AE"] = row.pop("EXT8_MIN_AE_sum") / (row.get("_ext8_n", 1))
                else:
                    row["EXT8_MIN_AE"] = float("nan")
            else:
                row.pop("EXT8_MAX_AE_sum", None); row.pop("EXT8_MIN_AE_sum", None)
            if row.get("_rv8_n", 0) > 0:
                # FIX: 统一命名为 ROLLVOL8_MSE
                row["ROLLVOL8_MSE"] = row.pop("ROLLVOL8_MSE_sum") / row.pop("_rv8_n")
            else:
                row.pop("ROLLVOL8_MSE_sum", None)
            results_list.append(row)

        if not results_list:
            self.logger.warning("No results generated from per-model comprehensive evaluation.")
            return pd.DataFrame()

        results_df = pd.DataFrame(results_list)
        
        # ---- 按主评估指标排序 ----
        key = primary_eval_metric_obj.name
        if key in results_df.columns:
            if hasattr(primary_eval_metric_obj, "greater_is_better"):
                ascending_sort = not primary_eval_metric_obj.greater_is_better
            else:                  # 无该属性 → 默认 **越小越好**
                ascending_sort = True

            try:
                results_df = results_df.sort_values(by=key, ascending=ascending_sort)
            except Exception as e:
                self.logger.warning(
                    f"Could not sort comprehensive results by primary eval_metric "
                    f"'{key}': {e}.  Falling back to model-name sort."
                )
                results_df = results_df.sort_values(by="model")
        
        self.logger.info(f"\n--- Comprehensive Per-Model Scores on Test Data for '{predictor.target}' (use_cache={use_cache}) ---")
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
            self.logger.info(f"\n{results_df}")

        return results_df

    def get_predictions(self,
                        predictor: TimeSeriesPredictor,
                        historical_data: TimeSeriesDataFrame,
                        known_covariates_for_prediction_period: Optional[TimeSeriesDataFrame] = None,
                        model: Optional[str] = None,
                        use_cache: bool = True
                        ) -> Optional[TimeSeriesDataFrame]:
        """
        使用指定模型（或最佳模型）进行预测。
        """
        if predictor is None:
            self.logger.error("Predictor is None, cannot make predictions.")
            return None
        
        model_to_predict_with = model if model else predictor.model_best
        # NEW: 预测前也确保别名注册，避免运行期 miss
        self._ensure_calibrator_aliases_registered(model_to_predict_with, predictor.prediction_length)

        available_models = [str(m) for m in predictor.model_names()]   # ← CHG
        if model_to_predict_with not in available_models:
            self.logger.error(f"Model '{model_to_predict_with}' for prediction not found. Available models: {available_models}")
            return None

        self.logger.info(f"Making predictions for target '{predictor.target}' using model '{model_to_predict_with}', use_cache={use_cache}...")
        # ... (rest of the prediction logic, including known_covariates checks) ...
        try:
            predictions = predictor.predict(
                historical_data,
                model=model_to_predict_with,
                known_covariates=known_covariates_for_prediction_period,
                use_cache=use_cache # 传递 use_cache 参数
            )
            # NEW: 预测产出后（log-return 空间）做一次值域校准
            if self._value_calib_tpl:
                predictions = self._apply_value_calibration_to_tsdf(predictions, model_to_predict_with)
 
            self.logger.info(f"Predictions generated successfully using model '{model_to_predict_with}'. Shape: {predictions.shape}")
            return predictions
        except Exception as e:
            self.logger.error(f"Error during prediction for model '{model_to_predict_with}', target '{predictor.target}': {e}", exc_info=True)
            return None
    def calculate_mae_from_predictions(
        self,
        predictions: TimeSeriesDataFrame,
        actual_values: Union[pd.Series, pd.DataFrame, TimeSeriesDataFrame],
        target_column_name_in_actual: Optional[str] = None,
        item_id_col: Optional[str] = None,
        timestamp_col: Optional[str] = None
    ) -> Optional[float]:
        try:
            col = _pick_point_forecast_column(predictions)
        except Exception:
            return None
        yhat = predictions[col]

        # —— 统一把 actual 转成 Series，并对齐到 yhat 的 MultiIndex ——
        if isinstance(actual_values, TimeSeriesDataFrame):
            tgt = target_column_name_in_actual or (actual_values.columns[0] if hasattr(actual_values, "columns") else None)
            if tgt is None or tgt not in actual_values.columns:
                return None
            ytrue = actual_values[[tgt]][tgt].reindex(yhat.index)
        elif isinstance(actual_values, pd.DataFrame):
            # 若已是 MultiIndex，显式重排到 (item_id, timestamp) 再取列；否则用传入列名组装 MultiIndex
            if isinstance(actual_values.index, pd.MultiIndex):
                try:
                    actual_values = actual_values.reorder_levels([ITEM_ID_COL, TIMESTAMP_COL]).sort_index()
                except Exception:
                    pass
            if isinstance(actual_values.index, pd.MultiIndex) and set(actual_values.index.names) == {ITEM_ID_COL, TIMESTAMP_COL}:

                tgt = target_column_name_in_actual or (actual_values.columns[0] if hasattr(actual_values, "columns") else None)
                if tgt is None or tgt not in actual_values.columns:
                    return None
                ytrue = actual_values[tgt].reindex(yhat.index)
            else:
                if not item_id_col or not timestamp_col:
                    return None
                if target_column_name_in_actual is None or target_column_name_in_actual not in actual_values.columns:
                    return None
                df = actual_values[[item_id_col, timestamp_col, target_column_name_in_actual]].copy()
                df[item_id_col] = df[item_id_col].astype(yhat.index.get_level_values(ITEM_ID_COL).dtype)
                df[timestamp_col] = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce").tz_convert(None)
                df = df.set_index([item_id_col, timestamp_col]).sort_index()
                ytrue = df[target_column_name_in_actual].reindex(yhat.index)
        else:
            # Series：若是 MultiIndex 且命名一致，直接对齐
            if isinstance(actual_values.index, pd.MultiIndex):
                # 显式设置层名，避免后续对齐时发出警告或错位
                actual_values.index = actual_values.index.set_names([ITEM_ID_COL, TIMESTAMP_COL])
                ytrue = actual_values.reindex(yhat.index)
            else:
                return None

        good = yhat.notna() & ytrue.notna()
        if not good.any():
            return None
        return float(mean_absolute_error(ytrue[good], yhat[good]))

        
    def restore_price_and_mae(
        self,
        logret_predictions: TimeSeriesDataFrame,   # from predictor.predict()
        logret_actual:    TimeSeriesDataFrame,
        ref_price_series: Optional[pd.Series],
    ) -> tuple[Optional[float], Optional[pd.DataFrame]]:
        """
        将 log-return 级别的预测/真实值还原为价格级，再计算 MAE。
        注意：ref_price_series 的索引应为 MultiIndex(item_id, timestamp)，
        其中 timestamp 为每个预测窗口起点 t0 对应的基准价时间键。
        """
        try:
            if ref_price_series is None:
                self.logger.warning(
                    "ref_price_series is None, skip price-level MAE restoration."
                )
                return None, None
            # 0) 规范化 ref_price_series 的时间索引到 tz-naive，避免与 test_data 不一致导致 searchsorted/对齐问题
            try:
                if isinstance(ref_price_series.index, pd.MultiIndex):
                    ids = ref_price_series.index.get_level_values(ITEM_ID_COL)
                    ts  = ref_price_series.index.get_level_values(TIMESTAMP_COL)
                    tsn = pd.DatetimeIndex(pd.to_datetime(ts, utc=True, errors="coerce")).tz_convert(None)
                    ref_price_series.index = pd.MultiIndex.from_arrays(
                        [ids, tsn], names=[ITEM_ID_COL, TIMESTAMP_COL]
                    )
            except Exception as _tz_norm_e:
                self.logger.debug("[restore] ref_price_series tz-normalize skipped: %s", _tz_norm_e)
            # ① 对预测和真实都取 log_ret 序列
            pred_col = _pick_point_forecast_column(logret_predictions)
            pred_log = logret_predictions[pred_col].copy()
            target_col = logret_actual.columns[0]
            true_log  = logret_actual[target_col].copy()

            # ── ① 反缩放：按 FeatureScaler 保存的均值/方差复原 ──
            scaler_stats = self._scaler_stats_cache
            if scaler_stats and target_col in scaler_stats:
                μ = scaler_stats[target_col].get("mean", 0.0)
                σ = scaler_stats[target_col].get("std", 1.0) or 1.0
                if σ < 1e-8:           # 常数列保护
                    σ = 1.0
                pred_log = pred_log * σ + μ
                true_log = true_log * σ + μ
            # ↳ 与预测行对齐，彻底消除 KeyError
            true_log_aligned = true_log.reindex(pred_log.index)
            # --- DEBUG ①：预测 & 真值 NaN 占比 ------------------------------
            self.logger.info(
                "[nan-ratio] pred_log=%.2f%%  true_log=%.2f%%",
                pred_log.isna().mean()*100,
                true_log_aligned.isna().mean()*100,
            )
            # ② 组装成同一张表，确保对齐
            df = pd.DataFrame({"pred": pred_log, "true": true_log_aligned}).dropna()
            if df.empty:
                self.logger.debug(
                    "[restore]  ❌  overlap=0  —  pred rows=%d, true rows=%d",
                    len(pred_log), len(true_log)
                )
                return None, None

            # ③ 把 MultiIndex 拆成两列方便 groupby，并计算 horizon 序号 (1…H)
            df.reset_index(inplace=True)
            item_col, ts_col = ITEM_ID_COL, TIMESTAMP_COL
            # 改为按位置计数，避免不同频率/缺口导致错配
            df["h"]  = df.groupby(item_col).cumcount() + 1
            # ── 1) 校验 baseline 是否齐全（ref_price_series 为 MultiIndex）──
            missing_ids = (
                set(df[item_col].unique())
                - set(ref_price_series.index.get_level_values(item_col))
            )

            if missing_ids:                          # 立即报错，省得后面才发现
                raise ValueError(
                    f"ref_price_series 缺少 {len(missing_ids)} 个 item_id 的基准价："
                    f"{list(missing_ids)[:5]} …"
                )

            def _to_price(sub):
                iid      = sub[item_col].iloc[0]
            
                # FIX: 正确寻找 t0（小于首个预测时间 t1 的最近一条）
                t1 = sub[ts_col].iloc[0]
                try:
                    ts_i = ref_price_series.loc[iid].index
                    pos = ts_i.searchsorted(t1, side="left") - 1
                    if pos < 0:
                        raise KeyError(
                            f"No baseline earlier than first prediction time for (item_id={iid}, ts1={t1})."
                        )
                    t0 = ts_i[pos]
                    baseline = ref_price_series.loc[(iid, t0)]
                except KeyError:
                    raise KeyError(
                        f"Baseline price missing for (item_id={iid}) around first prediction time {t1}. "
                        f"Ensure ref_price_series contains a t0 < t1."
                    )

                # t0 的 high  =  baseline × exp(log_ret₁) ，后续累乘
                cum_log = sub["log_ret"].cumsum()
                px_vals = baseline * np.exp(cum_log.values)
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.info(
                        "[baseline] iid=%s  P0=%.2f  first_log=%.6f  first_price=%.2f",
                        iid, baseline, sub['log_ret'].iloc[0], px_vals[0]
                    )
                # ✅ 先 item_id，再 timestamp
                px_idx  = pd.MultiIndex.from_arrays(
                    [sub[item_col].values, sub[ts_col].values],
                    names=[item_col, ts_col],
                )
                # --- DEBUG ③：检查单条索引顺序 ------------------------------
                self.logger.info(
                    "[idx-check] iid=%s  idx_names=%s  first_key=%s",
                    iid, px_idx.names, px_idx[0] if len(px_idx) else "∅"
                )
                return pd.Series(px_vals, index=px_idx, name="price")

            # ---------- DEBUG: 验证 groupby.apply 结果的数据结构 ----------
            # .apply(...) 之后可能残留额外 level——一次性压平到 2-level
            tmp_pred = (df[[item_col, ts_col, "pred"]]
                        .rename(columns={"pred": "log_ret"})
                        .groupby(item_col, group_keys=False)
                        .apply(_to_price))
            tmp_true = (df[[item_col, ts_col, "true"]]
                        .rename(columns={"true": "log_ret"})
                        .groupby(item_col, group_keys=False)
                        .apply(_to_price))
            for s in (tmp_pred, tmp_true):
                if s.index.nlevels > 2:           # ← 关键：保证只有 item_id / timestamp 两层
                    s.index = s.index.droplevel(list(range(s.index.nlevels - 2)))
            def _df_to_series(df_wide, new_name):
                if isinstance(df_wide, pd.Series):
                    return df_wide.rename(new_name)
                while isinstance(df_wide, pd.DataFrame):
                    try:
                        df_wide = df_wide.stack(future_stack=True)
                    except TypeError:
                        df_wide = df_wide.stack()
                return df_wide.rename(new_name)
            price_pred = _df_to_series(tmp_pred, "pred_price")
            price_true = _df_to_series(tmp_true, "true_price")
            # ── NEW 🔧：彻底统一索引顺序 & 层级数 ────────────────────────────
            for s in (price_pred, price_true):
                # ① 若 apply 残留 3 层以上，先一次性丢掉多余前导层
                if s.index.nlevels > 2:
                    s.index = s.index.droplevel(list(range(s.index.nlevels - 2)))
                # ② 强制按 (item_id, timestamp) 排序
                s.index = s.index.reorder_levels([item_col, ts_col])
                s.index = s.index.set_names([item_col, ts_col])

            # --- DEBUG ④：打印还原价样例（现在数值应 ≈ 实盘） -------------------------------
            self.logger.info(
                "[price-debug] price_pred head:\n%s",
                price_pred.head(16).to_string()
            )
            self.logger.info(
                "[price-debug] price_true head:\n%s",
                price_true.head(16).to_string()
            )

            # —— ❶ 统一索引层级 ——  
            #   groupby.apply 可能残留第 0 层，为避免之后 join/concat 把
            #   3 层索引误当成 2 层再 reorder_levels，这里先压平：
            for s in (price_pred, price_true):
                if s.index.nlevels > 2:
                    # *一次性* 丢掉最前面的多余 level
                    drop_lv = list(range(s.index.nlevels - 2))
                    s.index = s.index.droplevel(drop_lv)
                s.index = s.index.set_names([item_col, ts_col])
            # 如需调试，可改成 logger.debug(...)
            self.logger.info(
                "[debug-restore] price_pred/head:\n%s",
                price_pred.head().to_string()
            )
            restored_prices_df = pd.concat([price_pred, price_true], axis=1).sort_index()
            self.logger.info(
                "[join-check] restored_rows=%d  head:\n%s",
                len(restored_prices_df),
                restored_prices_df.head(3).to_string()
            )
            if restored_prices_df.index.nlevels > 2:
                restored_prices_df.index = restored_prices_df.index.droplevel(
                    list(range(restored_prices_df.index.nlevels - 2))
                )

            # 若 concat 后又意外出现 >2 层（极少见），同样压平
            if restored_prices_df.index.nlevels > 2:
                drop_lv = list(range(restored_prices_df.index.nlevels - 2))
                restored_prices_df.index = restored_prices_df.index.droplevel(drop_lv)
            restored_prices_df.index = restored_prices_df.index.set_names([item_col, ts_col])
 

            if self.logger.isEnabledFor(logging.DEBUG):
                try:
                    first_iid = restored_prices_df.index.get_level_values(ITEM_ID_COL)[0]
                    self.logger.info(
                        "[restore-debug] item_id=%s  first-64 rows ↓\n%s",
                        first_iid,
                        restored_prices_df.loc[first_iid].head(64).to_string()
                    )
                except Exception as dbg_exc:
                    # 打印失败时给出简要提示，不影响主流程
                    self.logger.info(
                        "[restore-debug] print failed: %s  (shape=%s)",
                        dbg_exc, restored_prices_df.shape
                    )
            # —— ❸ 同步 horizon 序列 ——————————————————————————
            h_series = (df.set_index([item_col, ts_col])["h"]
                          .rename("h")
                          .reorder_levels([item_col, ts_col]))
            restored_prices_df = restored_prices_df.join(h_series, how="inner")
            merged = restored_prices_df.dropna().copy()
            merged.dropna(inplace=True)
            if merged.empty:
                self.logger.info(
                    "[restore]  ❌  merged empty after concat  —  "
                    "price_pred=%d rows, price_true=%d rows",
                    len(price_pred), len(price_true)
                )
                # baseline 缺失就直接记录 & 跳过，以免误生成错误价格
                missing_ids = (
                    set(df[item_col].unique())
                    - set(ref_price_series.index.get_level_values(item_col))
                )
                if missing_ids:
                    self.logger.warning("[baseline] 跳过缺 baseline 的序列: %s", list(missing_ids)[:5])
                    df = df[~df[item_col].isin(missing_ids)]
                    if df.empty:
                        return None, None
                    return None, None
            # ⑤ 逐 horizon 计算 MAE，再对 1…H 做平均
            per_h_mae = (
                merged.reset_index()
                      .groupby("h", sort=False)
                      .apply(lambda s: mean_absolute_error(
                          s["true_price"].astype(float).values,
                          s["pred_price"].astype(float).values))
            ).astype(float)          # <- 保证 dtype 为纯 float
            # --- DEBUG ⑥：最差 horizon MAE ---------------------------
            if not per_h_mae.empty:
                self.logger.info(
                    "[mae-horizon] worst 3 horizons: %s",
                    per_h_mae.nlargest(3).to_dict()
                )
            # -------- 日志：哪些 horizon 无效？ --------
            bad_h = per_h_mae[~np.isfinite(per_h_mae)]
            if not bad_h.empty:
                logging.info(
                    "⚠︎ horizons with non-finite MAE: %s", bad_h.index.tolist()
                )
            # ---- Series → 标量：容错转换 ----
            try:
                mae_final: float = float(per_h_mae.mean())
            except TypeError:            # 若依旧返回 Series，再求一次均值
                mae_final = float(per_h_mae.mean().mean())
            # ---- 新增：计算并打印「前 8 分钟」平均 MAE ----
            if not per_h_mae.empty:
                mae_first8 = float(per_h_mae.loc[per_h_mae.index <= 8].mean())
                logging.info(
                    "MAE_price (1-8 min avg): %.4f   |   horizons used: %d",
                    mae_first8,
                    min(8, len(per_h_mae)),
                )
                # ⑥ 调试：打印当前窗口 **已还原价格** 前 8 行
                logging.info(
                    "\n[restore] first few rows (price level):\n%s",
                    merged.head(8).to_string()
                )
            return mae_final, merged       # merged 含 pred_price/true_price/h
        except Exception as e:
            logging.error(f"Error restoring price & MAE: {e}", exc_info=True)
            return None, None


def _pick_point_forecast_column(pred_df: pd.DataFrame, prefer: List[str] | None = None) -> str:
    """
    依据优先级在预测 DataFrame 中选出“代表点预测”列名。
    - prefer: 手动指定的优先级列表。默认 ["mean", "0.5", "median", "50%"]。
    - 若以上都不存在，则在形如 "0.25" "0.75" 的列里选一个最接近 0.5 的。
    - 如果还找不到，回退到第 0 列。
    """
    if prefer is None:
        prefer = ["mean", "0.5", "median", "50%"]

    # 1) 明确首选
    for col in prefer:
        if col in pred_df.columns:
            return col

    # 2) 优先找包含 0.5 的常见命名（如 'quantile-0.5', 'q0.5'）
    half_like = [c for c in pred_df.columns if re.search(r"(?:^|[-_])0?\.?5(?:$)", str(c))]
    for c in half_like:
        return c
    # 3) 找所有列名里裸浮点数字的列
    float_like_cols = []
    for c in pred_df.columns:
        if re.fullmatch(r"\d*\.?\d+", str(c)):
            try:
                float_like_cols.append((abs(float(c) - 0.5), c))
            except ValueError:
                pass
    if float_like_cols:
        # 选距离 0.5 最近者
        _, chosen = sorted(float_like_cols)[0]
        return chosen

    # 4) 兜底：第 0 列
    return pred_df.columns[0]

