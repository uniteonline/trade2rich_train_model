import logging, pickle
from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor
from typing import Union, Optional, List, Dict, Any, Iterable
from autogluon.common import space as ag_space # 用于创建实际的Space对象
import re # 用于辅助解析字符串（如果需要更通用的解析）
# 假设您的自定义模块可以被Python解释器找到
from dataloader.utils import load_config,FeatureScaler,_normalize_multiindex_ts
from dataloader.data_loader import CryptoDataLoader
from train.model import ModelTrainer
from train.model_evaluator import ModelEvaluator
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_absolute_error
from probability_calibrator import CalibratorRegistry
import numpy as np    
import os
import pandas as pd                      
from pathlib import Path               
from typing import Iterable
try:
    # AutoGluon(1.4.0)/GluonTS(PyTorch) 需要传 DistributionOutput 实例。
    # 注意：PyTorch 端“高斯”分布类名是 NormalOutput 不是 GaussianOutput。
    from gluonts.torch.distributions import StudentTOutput, NormalOutput  # type: ignore
except Exception as e:
    raise ImportError(
        "无法导入 gluonts.torch.distributions.{StudentTOutput, NormalOutput}；"
        "请确认已安装与 AutoGluon 1.4.0 兼容的 GluonTS。"
    ) from e
# === 新增：统一的校准器基目录（可用 CALIB_BASE_DIR 覆盖），默认写入 /home/ubuntu/autogluon/models ===
CALIB_BASE_DIR = Path(os.environ.get("CALIB_BASE_DIR", "/home/ubuntu/autogluon/models")).resolve()
CALIB_BASE_DIR.mkdir(parents=True, exist_ok=True)
# ─────────── utils ───────────
def _p_raw_from_rr(y_pred_series, y_true_series, beta_k: float = 2.0) -> np.ndarray:
    """
    按你在 calc_ev_components() 里的 RR-→logistic-→β-平滑 公式，
    把每个样本映射成 “未校准胜率” (0,1)。
    这里只给出一个极简实现——请根据业务需要调整：
        rr  = |y_pred - y_true| / max(1e-9, |y_true.shift(1) - y_true|)
        pₗ  = 1 / (1 + exp(-(rr-1)*1.2))
        p̂   = (pₗ + β) / (1 + 2β)
    """
    # 这里用相邻真实值差作为粗略失败成本（只是示例）
    fail_cost = (y_true_series - y_true_series.shift(1)).abs().replace(0, 1e-9)
    r_edge    = (y_pred_series - y_true_series).abs()
    rr        = (r_edge / fail_cost).clip(lower=1e-3, upper=100)
    p_logit   = 1.0 / (1.0 + np.exp(-(rr - 1.0) * 1.2))
    p_raw     = (p_logit + beta_k) / (1.0 + 2.0 * beta_k)
    return p_raw.astype("float64")             # ndarray (N,)
# ── NEW: 简单仿射值域校准器（不会台阶化，保留/放大波动） ─────────────────
class _AffineCalibrator:
    """y' = a*y + b；用于值域校准，避免等渗造成的分段/截断。"""
    def __init__(self, a: float, b: float):
        self.a = float(a); self.b = float(b)
    def predict(self, x):
        import numpy as _np
        x = _np.asarray(x, dtype="float64")
        return self.a * x + self.b

ITEM_ID_COL = "item_id"
TIMESTAMP_COL = "timestamp"
def _build_time_features(ts_like: Union[pd.Series, pd.DatetimeIndex, list, np.ndarray]) -> pd.DataFrame:
    """
    基于时间戳构造已知协变量（历史与未来都适用）。
    统一先转为 tz-naive 的 DatetimeIndex，避免 Series 分支与可空整数/时区交互导致的全 NaN。
    """
    # 统一：任何输入 → DatetimeIndex(naive)
    idx = pd.DatetimeIndex(pd.to_datetime(ts_like, utc=True, errors="coerce")).tz_convert(None)
    # 直接从 Index 提取部件（避免 .dt 可空整数链路）
    hours = idx.hour
    minutes = idx.minute
    dows = idx.dayofweek

    minute_total = hours * 60 + minutes
    # 用浮点运算，避免整除、可空整数参与 ufunc 的坑
    minute_sin = np.sin(2 * np.pi * (minute_total.astype("float64") / 1440.0))
    minute_cos = np.cos(2 * np.pi * (minute_total.astype("float64") / 1440.0))
    dow_sin = np.sin(2 * np.pi * (dows.astype("float64") / 7.0))
    dow_cos = np.cos(2 * np.pi * (dows.astype("float64") / 7.0))

    df = pd.DataFrame(
        {
            "minute_sin": minute_sin,
            "minute_cos": minute_cos,
            "dow_sin": dow_sin,
            "dow_cos": dow_cos,
        },
        index=idx,
    ).astype("float64")
    return df
def _pick_quantile_col(cols, q):
    """
    在 AutoGluon 预测列中选择最接近 quantile=q 的那一列。
    常见列名形态：'0.05'、'0.50'、'0.90' 或 'mean'（无 'quantile-*' 前缀）。
    """
    # 1) 直接匹配常见格式
    q = float(q)
    cands = [f"{q:.2f}", f"{q:.3f}", f"{q:.1f}"]
    for c in cands:
        if c in cols:
            return c
    # 2) 从可转 float 的列名里选与 q 最近的
    pairs = []
    for c in cols:
        try:
            val = float(str(c))
            pairs.append((abs(val - q), c))
        except ValueError:
            pass
    if pairs:
        pairs.sort()
        return pairs[0][1]
    # 3) 兜底：如果真的找不到，回退第一列（避免 KeyError）
    try:
        return list(cols)[0]
    except Exception:
        raise KeyError(f"No quantile-like column found for q={q}, available={list(cols)}")

class AutogluonTrainingPipeline:
    def __init__(self, config_path: str = "config/config.high.yaml"):
        self.config = load_config(config_path)
        if self.config is None:
            raise ValueError(f"Failed to load config from {config_path}")

        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            log_format = self.config.get("logging_params", {}).get(
                "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            log_level_str = self.config.get("logging_params", {}).get("level", "INFO").upper()
            formatter = logging.Formatter(log_format)
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.propagate = False
            self.logger.setLevel(getattr(logging, log_level_str, logging.INFO))

        self._load_parameters()

        # ---------- calibrator ----------
        # 用 set 记录已拟合 / 已加载的校准器，允许多 target 独立管理
        self._calibrators_fitted: set[str] = set()
        self.logger.info("AutogluonTrainingPipeline initialized.")

    def _load_parameters(self):
        dl_params = self.config["data_loader_params"]
        train_params = self.config["training_params"]
        cov_params = self.config["covariate_params"]
        run_settings = self.config["pipeline_run_settings"]

        self.csv_path = dl_params["csv_path"]
        self.ts_col_name_in_csv_config = dl_params.get("ts_col_name", "ts") # CSV中的原始名或索引
        self.item_id_val_config = dl_params.get("item_id", "btc_min")
        self.item_id_col_for_ag = "item_id" # AutoGluon期望的列名

        self.trimmer_cols_to_check = dl_params.get("trimmer_cols_to_check")

        self.cache_dir_for_loader = dl_params.get("cache_dir")

        self.prediction_length = train_params.get("prediction_length", 32)
        self.eval_metric = train_params.get("eval_metric", "MAE")
        self.trainer_save_path_prefix = train_params.get("trainer_save_path_prefix", "ag_pipeline")
        self.fit_presets = train_params.get("fit_presets", "medium_quality")
        self.fit_time_limit_common = train_params.get("fit_time_limit")
        self.use_tuning_data_common = train_params.get("use_tuning_data", True)
        self.random_seed = train_params.get("random_seed", None)          # NEW
        self.enable_ensemble = train_params.get("enable_ensemble", True)  # NEW
        self.test_num_windows  = train_params.get("test_num_windows")     # ← 50

        self.hyperparameters_common = train_params.get("hyperparameters", {})      # ← 先定义
        self.hyperparameter_tune_kwargs_common = train_params.get("hyperparameter_tune_kwargs")
        # --- 关键修复：稳定来源的 context_length ---
        # 用 training_params.context_length 显式控制 split 所需的历史窗口，
        # 若未在配置中提供，则回退到 832（与之前实验保持一致）。
        self.context_length = int(train_params.get("context_length", 832))
        # （可选）如果你想从超参里“尽力推断”更大的 context_length，再做一次保守覆盖：
        def _maybe_infer_context_len_from_hps(hps, cur):
            try:
                cand = []
                if isinstance(hps, dict):
                    for v in hps.values():
                        # 单配置：dict
                        if isinstance(v, dict):
                            cl = v.get("context_length", None)
                            if isinstance(cl, (int, float)): cand.append(int(cl))
                        # 多配置：list[dict]
                        elif isinstance(v, list):
                            for cfg in v:
                                if isinstance(cfg, dict):
                                    cl = cfg.get("context_length", None)
                                    if isinstance(cl, (int, float)): cand.append(int(cl))
                return max([cur] + cand) if cand else cur
            except Exception:
                return cur
        self.context_length = _maybe_infer_context_len_from_hps(self.hyperparameters_common, self.context_length)

        self.hyperparameter_tune_kwargs_common = train_params.get("hyperparameter_tune_kwargs") # 可能为 None
        # 新增: 加载 num_val_windows, refit_full, 和 quantile_levels 的通用设置
        self.num_val_windows_common = train_params.get("num_val_windows", 1)  # 如果配置中没有，默认为1
        self.refit_full_common = train_params.get("refit_full", False)
        self.refit_every_n_windows_common = train_params.get("refit_every_n_windows")   # ← NEW
        self.quantile_levels_common = train_params.get("quantile_levels")  # 如果配置中没有，默认为None，AutoGluon会使用其内部默认值


        self.known_covariates_names_common = cov_params.get("known_covariates_names", [])
        self.targets_to_train = run_settings.get("targets_to_train", [])
        self.cols_to_exclude_from_scaling_config = run_settings.get("cols_to_exclude_from_scaling", [])
        # 读取新加入的 log_return_cols，供 DataLoader 使用
        self.log_return_cols = run_settings.get(
            "log_return_cols", ["open", "high", "low", "close"]
        )
        self.target_specific_params_config = self.config.get("target_specific_params", {})
        self.calib_num_windows = train_params.get("calib_num_windows", 60)
        self.calib_num_stride  = train_params.get("calib_num_stride", self.prediction_length)
        # NEW: 评估阶段的校准模板（分开配置）
        #  - eval_prob_calibrator_tpl: 概率校准（Isotonic 等，用于 Brier/ECE/LogLoss）
        #  - eval_value_calibrator_tpl: 值域校准（分段线性/温度等，用于回报/价格的点值调整）
        # 兼容旧字段：eval_calibrator_tpl（若存在则仅作为 value 的后备）
        self.eval_prob_calibrator_tpl  = train_params.get("eval_prob_calibrator_tpl", None)
        self.eval_value_calibrator_tpl = train_params.get("eval_value_calibrator_tpl", None)
        self.eval_calibrator_tpl       = train_params.get("eval_calibrator_tpl", None)  # backward-compat
    # -------- logging helpers --------
    def _log_cov_stats(self, tag: str, df_like, cols: Iterable[str], is_tsdf: bool = False) -> None:
        try:
            sub = df_like.loc[:, cols] if is_tsdf else df_like[cols]
        except Exception:
            try:
                present = [c for c in cols if c in (df_like.columns if not is_tsdf else df_like.columns)]
                sub = df_like.loc[:, present] if is_tsdf else df_like[present]
                self.logger.warning("[cov-log:%s] requested=%s  present=%s", tag, list(cols), present)
            except Exception as e:
                self.logger.warning("[cov-log:%s] failed to slice cols=%s : %s", tag, cols, e)
                return
        try:
            na_rate = sub.isna().mean().to_dict()
            nunq = sub.nunique(dropna=True).to_dict()
            desc = sub.describe().T[["min","max"]].to_dict("index")
            head = sub.head(3).to_string()
            self.logger.info("[cov-log:%s] na_rate=%s", tag, {k: round(float(v),4) for k,v in na_rate.items()})
            self.logger.info("[cov-log:%s] nunique(dropna)=%s", tag, nunq)
            self.logger.info("[cov-log:%s] min/max(sample)=%s", tag, {k: {"min": v.get("min"), "max": v.get("max")} for k,v in desc.items()})
            self.logger.info("[cov-log:%s] head(3):\n%s", tag, head)
        except Exception as e:
            self.logger.warning("[cov-log:%s] stats failed: %s", tag, e)

    def _recompute_time_cov_in_tsdf(self, tsdf: TimeSeriesDataFrame, cols: Iterable[str]) -> TimeSeriesDataFrame:
        """当发现时间特征在 TSDF 里全 NaN 时，用索引中的 timestamp 现算一份再回填。"""
        idx_ts = tsdf.index.get_level_values(TIMESTAMP_COL)
        tf = _build_time_features(idx_ts)
        # 与 TSDF 对齐（MultiIndex → 逐行值）
        for c in cols:
            if c in tf.columns and c in tsdf.columns:
                try:
                    tsdf[c] = tf[c].astype("float64").values
                except Exception as e:
                    self.logger.warning("[cov-fix] failed to assign %s: %s", c, e)
        return tsdf

    def _prepare_data_splits_from_pd(
            self,
            full_pd_df: pd.DataFrame,
            timestamp_col: str,
            current_pred_len: int,
            use_tuning: bool,
            calib_num_windows: int,
        ):
     
        n_total_timestamps = len(full_pd_df[timestamp_col].unique())
        self.logger.info(f"Total unique timestamps for splitting (from pd_df): {n_total_timestamps}")
        # -------- 1) 由 test_num_windows 决定 ----------
        if self.test_num_windows is not None:
            # 需要的测试行数 = context + windows × pred_len
            n_test = self.context_length + self.test_num_windows * current_pred_len

            # ──────────────────────────────────────────────────────────────
            # 关键修改：**额外再向前预裁 2 个 pred_len**（用于后续逻辑缓冲）
            #   - 目的：保证后续 “max_test_end_allowed” 裁剪时，
            #         实际剩下的行数仍是原本期望的 windows×pred_len。
            #   - 场景：当前业务固定要求多裁掉 128 行 (= 2 × pred_len=32)。
            # ──────────────────────────────────────────────────────────────
            n_test += 2 * current_pred_len     # ← 预先“多要”128行
        else:
            n_test = 0   # 走原先逻辑


        n_test = min(n_test, n_total_timestamps - current_pred_len)  # 再次确保测试集不会耗尽训练数据
        if n_test < current_pred_len:
            n_test = current_pred_len

        # ------------------------------------------------------------------
        # ☆ 关键新增：保证“测试集最后一行 + prediction_length 步”不超过原数据末尾
        # ------------------------------------------------------------------
        csv_last_ts = full_pd_df[timestamp_col].max()
        freq_minutes = 1                      # <—— 数据时间粒度（1 min）
        max_test_end_allowed = csv_last_ts - pd.Timedelta(
            minutes=freq_minutes * current_pred_len
        )
        self.logger.info(
            "[split] csv_last_ts=%s  max_test_end_allowed=%s  tentative_end=%s",
            csv_last_ts, max_test_end_allowed,
            sorted(full_pd_df[timestamp_col].unique())[-1],
        )
        # 目前按 n_test 推算出的测试集结束时间
        tentative_test_end_time = sorted(full_pd_df[timestamp_col].unique())[-1]

        if tentative_test_end_time > max_test_end_allowed:
            # --------------------------------------------------------------
            # ① 计算需要“后退”的分钟数 raw_gap
            # ② 将 raw_gap 向上取整到 prediction_length 的整数倍
            #    这样裁切后仍保持 “context + k×pred_len” 结构
            # --------------------------------------------------------------
            # Δ分钟数（无需 +1，直接向上取整到 prediction_length）
            raw_gap = int(
                (tentative_test_end_time - max_test_end_allowed)
                / pd.Timedelta(minutes=freq_minutes)
            )

            over_steps = (
                (raw_gap + current_pred_len - 1) // current_pred_len
            ) * current_pred_len

            # ③ 更新 n_test：既不能低于 context_length，也保持对齐
            new_n_test = max(self.context_length, n_test - over_steps)
            if new_n_test != n_test:
                self.logger.info(
                    f"[split-adjust] Shrinking test set from {n_test} → {new_n_test} "
                    f"to keep {current_pred_len} future steps within data range."
                )
            n_test = new_n_test

        n_tuning = 0
        if use_tuning:
            n_tuning = max(current_pred_len, int(n_total_timestamps * 0.15))
            if (n_total_timestamps - n_test - n_tuning) < current_pred_len:
                n_tuning = max(0, n_total_timestamps - n_test - current_pred_len)
        # ---------- 计算 calibration 行数 ----------
        # 每个 rolling-window 预测段需要：
        #   · 前置 context_length
        #   · 以及 horizon (= current_pred_len)
        # 若窗口之间相隔 stride(minute) 步，则
        #   第 k 个窗口起点距离首窗口 = k * calib_num_stride
        # 因而覆盖 calib_num_windows 个窗口所需的 **最小** 行数：
        #   context_length                   # 第一窗的历史
        # + (calib_num_windows-1)*calib_num_stride  # 滑动间隔
        # + current_pred_len                # 最后一窗的预测段
        #
        n_calib = (
            self.context_length
            + (calib_num_windows - 1) * self.calib_num_stride
            + current_pred_len
        )
        # ─────────── NEW: 额外再为校准段预留 1×prediction_length ───────────
        # 目的：让最后一个滑窗的预测 horizon 也全部落在校准区间内，
        #      避免 “真值缺 32 行” 导致样本损失。
        n_calib += current_pred_len
        self.logger.info(
            "[split] extending n_calib by +%d (prediction_length) → %d rows",
            current_pred_len, n_calib
        )
        if (n_total_timestamps - n_test - n_tuning - n_calib) < self.context_length:
            n_calib = max(0, n_total_timestamps - n_test - n_tuning - self.context_length)

        n_train = n_total_timestamps - n_test - n_tuning - n_calib
        self.logger.info(
            f"Calculated split points: n_train={n_train}, "
            f"n_calib={n_calib}, n_tuning={n_tuning}, n_test={n_test}"
        )
        if n_train < current_pred_len:
            self.logger.error(f"Train data size ({n_train}) < prediction length ({current_pred_len}). Critical error.")
            empty_pd_df = full_pd_df.iloc[0:0]
            return empty_pd_df, empty_pd_df, empty_pd_df, empty_pd_df

        unique_timestamps_sorted = sorted(full_pd_df[timestamp_col].unique())
        train_end_idx = min(n_train - 1, len(unique_timestamps_sorted) - 1)
        train_end_time = unique_timestamps_sorted[train_end_idx]
        train_data_pd = full_pd_df[full_pd_df[timestamp_col] <= train_end_time].copy()

        # ---------- 切 calibration ----------
        calib_end_idx = train_end_idx + n_calib
        calib_end_time = unique_timestamps_sorted[calib_end_idx] if n_calib else train_end_time
        calib_data_pd = full_pd_df[
            (full_pd_df[timestamp_col] > train_end_time) &
            (full_pd_df[timestamp_col] <= calib_end_time)
        ].copy()

        remaining_data_pd = full_pd_df[full_pd_df[timestamp_col] > calib_end_time].copy()

        # # 🛡️ 关键补丁：保证测试集最后一行 ≤ max_test_end_allowed
        if not remaining_data_pd.empty:
            real_test_end = remaining_data_pd[timestamp_col].max()
            if real_test_end > max_test_end_allowed:
                self.logger.info(
                    f"[split-adjust] cropping test tail: {real_test_end} → {max_test_end_allowed}"
                )
                remaining_data_pd = remaining_data_pd[
                    remaining_data_pd[timestamp_col] <= max_test_end_allowed
                ]
                # 更新 n_test 仅用于日志
                n_test = len(remaining_data_pd[timestamp_col].unique())
        tuning_data_pd = None
        test_data_pd = None



        if use_tuning and n_tuning > 0 and not remaining_data_pd.empty:
            # 从 remaining_data_pd 中获取唯一时间戳用于分割 tuning 和 test
            remaining_unique_timestamps = sorted(remaining_data_pd[timestamp_col].unique())
            if len(remaining_unique_timestamps) >= n_tuning:
                tuning_end_idx = min(n_tuning - 1, len(remaining_unique_timestamps) - 1)
                tuning_end_time = remaining_unique_timestamps[tuning_end_idx]
                tuning_data_pd = remaining_data_pd[remaining_data_pd[timestamp_col] <= tuning_end_time].copy()
                test_data_pd = remaining_data_pd[remaining_data_pd[timestamp_col] > tuning_end_time].copy()
            else: # tuning 数据不足，全部给 test
                self.logger.warning("Not enough remaining data for specified tuning set. Assigning all remaining to test.")
                test_data_pd = remaining_data_pd.copy()
        else: #不使用tuning 或者 remaining_data_pd 为空
            test_data_pd = remaining_data_pd.copy()
        # ──────────────────────────────────────────────────────────────
        # 现在**统一**把 “t0-1min” 插到 test 的最前面（如有）
        # 若该行被 tuning 吃掉，则从 tuning 中拿回（保证 test 的行齐备）
        # 同时用显式布尔标志记录是否真的插入成功
        # ──────────────────────────────────────────────────────────────
        extra_row_inserted = False
        if test_data_pd is not None and not test_data_pd.empty:
            first_test_ts = test_data_pd[timestamp_col].min()
            extra_ts      = first_test_ts - pd.Timedelta(minutes=1)
            extra_rows    = full_pd_df[full_pd_df[timestamp_col] == extra_ts]
            if not extra_rows.empty:
                # 如果 use_tuning，且 extra_ts 恰在 tuning 内，把它移到 test
                if use_tuning and tuning_data_pd is not None and not tuning_data_pd.empty:
                    in_tuning_mask = tuning_data_pd[timestamp_col] == extra_ts
                    if in_tuning_mask.any():
                        test_data_pd = pd.concat(
                            [tuning_data_pd.loc[in_tuning_mask], test_data_pd]
                        ).sort_values(timestamp_col)
                        tuning_data_pd = tuning_data_pd.loc[~in_tuning_mask]
                        extra_row_inserted = True
                    else:
                        test_data_pd = pd.concat([extra_rows, test_data_pd]).sort_values(timestamp_col)
                        extra_row_inserted = True
                else:
                    test_data_pd = pd.concat([extra_rows, test_data_pd]).sort_values(timestamp_col)
                    extra_row_inserted = True

        # ============ 诊断：测试集行数为何不符？ =============
        expected_test_rows = (
            self.context_length
            + (self.test_num_windows or 0) * current_pred_len
            + (1 if extra_row_inserted else 0)
        )
        self.logger.info("[diag] extra_row_inserted=%s", extra_row_inserted)
        actual_test_rows = (
            len(test_data_pd[timestamp_col].unique())
            if test_data_pd is not None else 0
        )

        self.logger.info(
            "[diag] expected_test_rows=%d "
            "(context=%d + windows=%d×pred_len=%d)  "
            "actual_test_rows=%d",
            expected_test_rows,
            self.context_length,
            self.test_num_windows or 0,
            current_pred_len,
            actual_test_rows,
        )

        # 进一步打印测试集首/尾时间戳及其跨度，方便确认裁切
        if test_data_pd is not None and not test_data_pd.empty:
            ts_sorted = test_data_pd[timestamp_col].sort_values()
            span_min = (
                int((ts_sorted.iloc[-1] - ts_sorted.iloc[0]).total_seconds() // 60) + 1
            )
            self.logger.info(
                "[diag] test_set first_ts=%s  last_ts=%s  "
                "span=%d minutes (should≈actual_test_rows)",
                ts_sorted.iloc[0],
                ts_sorted.iloc[-1],
                span_min,
            )

        # 原有汇总日志下移，保持输出格式不变
        self.logger.info(
            "Pandas DF split: Train %d, Calib %d, Tuning %d, Test %d",
            len(train_data_pd),
            len(calib_data_pd) if calib_data_pd is not None else 0,
            len(tuning_data_pd) if tuning_data_pd is not None else 0,
            len(test_data_pd) if test_data_pd is not None else 0,
        )
        return train_data_pd, calib_data_pd, tuning_data_pd, test_data_pd

    def _check_timestamp_continuity(
            self,
            df: pd.DataFrame,
            ts_col: str,
            freq: str = '1min',
            item_id_col: str = 'item_id'
        ) -> None:
        """在日志中报告每个 item_id 缺失的时间段。"""
        freq_delta = pd.Timedelta(freq)
        for iid, sub in df.groupby(item_id_col):
            gaps = sub[ts_col].sort_values().diff()
            bad = gaps[gaps > freq_delta]
            if not bad.empty:
                for ts, delta in bad.items():
                    self.logger.warning(
                        "[gap] item_id=%s  gap_start=%s  gap_len=%s",
                        iid, (ts - delta), delta
                    )

    # NEW: 仅定位问题——逐列统计并打印 NaN / ±Inf 的具体行，不做任何清洗
    def _audit_nan_inf(
        self,
        tag: str,
        df: pd.DataFrame | None,
        ts_col: str,
        item_id_col: str = "item_id",
        topn: int = 20,
    ) -> None:
        """
        对 df（按列）检查 NaN / ±Inf。逐列统计数量，并打印前 topn 条异常行的 (item_id, timestamp, value)。
        仅日志定位，不修改 df。
        """
        if df is None or df.empty:
            self.logger.info("[audit:%s] dataframe is empty or None — skip.", tag)
            return
        cols_to_check = [c for c in df.columns if c not in (item_id_col, ts_col)]        
        total_bad = 0
        summary = []
        # 逐列扫描
        for c in cols_to_check:
            # 尝试数值化以统一检查；非数值会被转为 NaN（仅用于定位）
            ser = pd.to_numeric(df[c], errors="coerce")
            arr = ser.to_numpy(dtype="float64", copy=False)
            nan_mask = ~np.isfinite(arr) & ~np.isinf(arr)  # NaN
            inf_mask = np.isinf(arr)                       # ±Inf
            bad_mask = nan_mask | inf_mask
            bad_n = int(bad_mask.sum())
            if bad_n:
                nan_n = int(nan_mask.sum())
                inf_n = int(inf_mask.sum())
                total_bad += bad_n
                summary.append((c, bad_n, nan_n, inf_n))
                self.logger.warning(
                    "[audit:%s] column='%s': bad=%d (NaN=%d, Inf=%d)",
                    tag, c, bad_n, nan_n, inf_n
                )
                # 打印前 topn 条异常行的关键定位信息
                cols_out = [item_id_col, ts_col, c]
                try:
                    sample = df.loc[bad_mask, cols_out].head(topn)
                except Exception:
                    # 以防万一列缺失
                    present = [col for col in cols_out if col in df.columns]
                    sample = df.loc[bad_mask, present].head(topn)
                self.logger.warning(
                    "[audit:%s] first %d bad rows for '%s':\n%s",
                    tag, len(sample), c, sample.to_string(index=False)
                )
        # 汇总
        if total_bad == 0:
            self.logger.info("[audit:%s] no NaN/Inf found in any column.", tag)
        else:
            summary_sorted = sorted(summary, key=lambda x: x[1], reverse=True)
            top5 = "\n".join([f"  {nm}: bad={b} (NaN={n}, Inf={i})"
                              for nm, b, n, i in summary_sorted[:5]])
            self.logger.warning("[audit:%s] summary (top 5 by bad count):\n%s", tag, top5)

    def _convert_pd_to_tsdf(self, pd_df: pd.DataFrame | None, item_id_col: str, timestamp_col: str) -> TimeSeriesDataFrame | None:
        if pd_df is None or pd_df.empty:
            return None
        if item_id_col not in pd_df.columns: # pragma: no cover
            self.logger.error(f"'{item_id_col}' column missing for TimeSeriesDataFrame conversion.")
            return None
        if timestamp_col not in pd_df.columns: # pragma: no cover
            self.logger.error(f"Timestamp column '{timestamp_col}' missing for TimeSeriesDataFrame conversion.")
            return None
        try:
            return TimeSeriesDataFrame.from_data_frame(
                pd_df,
                id_column=item_id_col,
                timestamp_column=timestamp_col
            )
        except Exception as e: # pragma: no cover
            self.logger.error(f"Error converting Pandas DF to TimeSeriesDataFrame: {e}", exc_info=True)
            self.logger.error(f"Pandas DF dtypes at failure:\n{pd_df.dtypes.to_string()}")
            self.logger.error(f"Pandas DF columns: {pd_df.columns.tolist()}")
            raise
    # --------- helpers for '方案二'（批量注册模板别名） ---------
    def _collect_model_names(self, predictor) -> list[str]:
        """尽量通用地收集所有将被评估的模型名（原始名，可能含 '/'）。"""
        try:
            names = list(predictor.model_names())
            if names:
                return names
        except Exception:
            pass
        try:
            lb = predictor.leaderboard(silent=True)
            if "model" in lb.columns:
                return lb["model"].tolist()
        except Exception:
            pass
        return ["MODEL"]

    def _register_eval_calibrator_aliases(
        self,
        *,
        model_names: list[str],
        pred_len: int,
        prob_tpl: str | None,
        value_tpl: str | None,
        calib_cfgs: dict[str, dict],
        value_base_pkl: str | None,
    ) -> None:
        """
        将评估阶段会用到的“模板名”全部展开为实际字符串，并注册成别名：
          - 概率侧：prob_tpl 形如 'pcal_xxx__{model}'
            映射到我们在训练阶段落下的 pkl：<stem>__<safe_model>.pkl
          - 值域侧：value_tpl 形如 'affine_low_{model}_h{h}'
            映射到我们前面为每个 (model,h) 落下的 pkl：<stem>__<safe_model>__h{h}.pkl
        注意：这里不重新训练任何校准器，只做“名字→同一 pkl”的别名注册。
        """
        # ---------- 概率校准别名 ----------
        if prob_tpl:
            m = re.match(r"^(.+?)__\{model\}$", prob_tpl.strip())
            if not m:
                self.logger.warning("[CalibAlias] eval_prob_calibrator_tpl '%s' 不匹配 'xxx__{model}'，跳过。", prob_tpl)
            else:
                base_prob_name = m.group(1)
                # 找到对应的校准器配置（不带 quantile_key 的，即“概率型”）
                target_cfg = None
                for _k, _cfg in (calib_cfgs or {}).items():
                    if _cfg.get("name") == base_prob_name and "quantile_key" not in _cfg:
                        target_cfg = _cfg
                        break
                if target_cfg is None:
                    self.logger.warning("[CalibAlias] 未在 target calibrators 里找到概率校准器 '%s' 的配置，跳过。", base_prob_name)
                else:
                    orig_name = Path(target_cfg["pkl_path"]).name
                    stem, suffix = Path(orig_name).stem, Path(orig_name).suffix
                    for raw_model in model_names:
                        safe_model = raw_model.replace("/", "_").replace("\\", "_")
                        # 训练阶段实际保存/注册过的 pkl（文件名里用 safe_model）
                        pkl_path = (CALIB_BASE_DIR / orig_name).with_name(f"{stem}__{safe_model}{suffix}")
                        if not pkl_path.exists():
                            self.logger.warning("[CalibAlias] 期望存在的概率校准 pkl 缺失：%s（model=%s）", pkl_path, raw_model)
                            continue
                        alias = prob_tpl.format(model=safe_model)
                        CalibratorRegistry.register_pickle(alias, str(pkl_path))
                        self.logger.info("[CalibAlias] prob: '%s' → %s", alias, pkl_path)
                        try:
                            self.logger.debug("[CalibAlias] prob registered? %s", CalibratorRegistry.is_registered(alias))
                        except Exception:
                            pass
        # ---------- 值域校准别名 ----------
        if value_tpl:
            # 这里我们只做“别名注册”：指向前面已为 (model,h) 落盘的仿射 pkl
            if not value_base_pkl:
                self.logger.warning("[CalibAlias] 已设置 value 模板 '%s'，但缺少 value_calibrator_pkl_path 基名。", value_tpl)
            else:
                base_name = Path(value_base_pkl).name
                stem, suffix = Path(base_name).stem, Path(base_name).suffix
                for raw_model in model_names:
                    safe_model = raw_model.replace("/", "_").replace("\\", "_")
                    for h in range(1, int(pred_len) + 1):
                        pkl_path = (CALIB_BASE_DIR / base_name).with_name(f"{stem}__{safe_model}__h{h}{suffix}")
                        if not pkl_path.exists():
                            # 可能该 (model,h) 未拟合（样本不足等）——仅提示，不中断
                            self.logger.debug("[CalibAlias] 缺少值域校准 pkl：%s（model=%s,h=%d）", pkl_path, raw_model, h)
                            continue
                        alias = value_tpl.format(model=safe_model, h=h)
                        CalibratorRegistry.register_pickle(alias, str(pkl_path))
                        self.logger.info("[CalibAlias] value: '%s' → %s", alias, pkl_path)
                        try:
                            self.logger.debug("[CalibAlias] value registered? %s", CalibratorRegistry.is_registered(alias))
                        except Exception:
                            pass
    def run_target_pipeline(self, target_col_name: str, is_scaler_fit_mode: bool):
        self.logger.info(f"--- Starting Pipeline for Target: {target_col_name} ---")
        
        specific_params = self.target_specific_params_config.get(target_col_name, {})
        current_pred_len = specific_params.get("prediction_length", self.prediction_length)
        current_eval_metric = specific_params.get("eval_metric", self.eval_metric)
        current_fit_presets = specific_params.get("fit_presets", self.fit_presets)
        current_fit_time_limit = specific_params.get("fit_time_limit", self.fit_time_limit_common)
        current_use_tuning = specific_params.get("use_tuning_data", self.use_tuning_data_common)
        current_known_cov_names = specific_params.get("known_covariates_names", self.known_covariates_names_common)
        
        # 新增: 获取当前目标的 num_val_windows, refit_full, 和 quantile_levels 设置
        current_num_val_windows = specific_params.get("num_val_windows", self.num_val_windows_common)
        current_refit_full = specific_params.get("refit_full", self.refit_full_common)
        current_refit_every_n_windows = specific_params.get(
            "refit_every_n_windows", self.refit_every_n_windows_common
        )
        current_quantile_levels = specific_params.get("quantile_levels", self.quantile_levels_common)
 
        is_eval_scaler_for_current_run = specific_params.get("is_eval_scaler_mode", not is_scaler_fit_mode)
        # 训练与预测用同一套 known cov（horizon_id 在历史为0，预测期动态设为1..H）
        predict_known_cov_names = list(current_known_cov_names or [])
        train_known_cov_names   = list(predict_known_cov_names)
        # ─────────────────────────────────────────────────────────────
        # 方案A：这三列只作为 past/observed covariates，不作为 known covariates
        #       （即：历史端可用，未来步不提供，避免“未来泄露”）
        # ─────────────────────────────────────────────────────────────
        _FORBID_FUTURE_KNOWN = {"feat_abslogret1", "feat_rvol8", "feat_range8"}
        if any(c in _FORBID_FUTURE_KNOWN for c in train_known_cov_names):
            self.logger.info("[方案A] Removing %s from known_covariates; will use as past covariates only.",
                             sorted(set(train_known_cov_names) & _FORBID_FUTURE_KNOWN))
        train_known_cov_names   = [c for c in train_known_cov_names   if c not in _FORBID_FUTURE_KNOWN]
        predict_known_cov_names = [c for c in predict_known_cov_names if c not in _FORBID_FUTURE_KNOWN]
        # 1. 初始化 CryptoDataLoader (返回未经缩放的 Pandas DataFrame 和时间戳列名)
        self.logger.info(f"Step 1: Initializing CryptoDataLoader for target '{target_col_name}' to load unscaled pandas data...")
        data_loader = CryptoDataLoader(
            csv_path=self.csv_path,
            ts_col_name=self.ts_col_name_in_csv_config, # CSV 中的原始时间戳列名或索引
            item_id=self.item_id_val_config,           # 从config加载的item_id值
            trimmer_cols_to_check=self.trimmer_cols_to_check,
            log_return_cols=self.log_return_cols,       # <<< 传入对数收益列
            cache_dir=self.cache_dir_for_loader         # CryptoDataLoader的缓存目录
        )
        
        # load_cleaned_pandas_df 返回 (cleaned_pandas_df, actual_timestamp_column_name)
        cleaned_full_pd_df, actual_ts_col_name_used, raw_price_df = (
            data_loader.load_cleaned_pandas_df()
        )
        # === NEW: 统一时间戳到 naive UTC，并在 (item_id, ts) 上做稳定排序与去重 ===
        # 目的：与推理端 _ensure_naive_utc() 完全对齐，避免 merge 未命中或滚动窗口次序差异
        for _df_name, _df in (("cleaned_full_pd_df", cleaned_full_pd_df),
                              ("raw_price_df", raw_price_df)):
            if _df is None or _df.empty:
                continue
            try:
                # 1) 解析为 UTC aware，再转回 naive（无 tz）
                _ts = pd.to_datetime(_df[actual_ts_col_name_used], errors="coerce", utc=True)
                bad = int(_ts.isna().sum())
                if bad:
                    self.logger.warning(
                        "[ts-norm] %s: %d NaT after parsing; downstream merges/rollings may drop them.",
                        _df_name, bad
                    )
                _df[actual_ts_col_name_used] = (
                    _ts.dt.tz_convert("UTC").dt.tz_localize(None)
                )
                # 2) 稳定排序，确保 diff/rolling 窗口顺序与推理端一致（mergesort 稳定）
                _df.sort_values(
                    [self.item_id_col_for_ag, actual_ts_col_name_used],
                    kind="mergesort",
                    inplace=True
                )
                # 3) 去重：如有重复键，保留最后一条，避免窗口混乱或 merge 多重命中
                before = len(_df)
                _df.drop_duplicates(
                    subset=[self.item_id_col_for_ag, actual_ts_col_name_used],
                    keep="last",
                    inplace=True
                )
                after = len(_df)
                if after != before:
                    self.logger.info(
                        "[ts-norm] %s: dropped %d duplicate keys on (%s, %s).",
                        _df_name, before - after, self.item_id_col_for_ag, actual_ts_col_name_used
                    )
            except Exception as _e:
                self.logger.warning("[ts-norm] %s timestamp normalization failed: %s", _df_name, _e)
        # === FIX: 直接基于当前行时间戳“按行生成再赋值”，避免 merge 键不一致导致全 NaN ===
        tf_all = _build_time_features(cleaned_full_pd_df[actual_ts_col_name_used])
        for _c in ["minute_sin", "minute_cos", "dow_sin", "dow_cos"]:
            # 逐行赋值（对齐行顺序），并保证 float64
            cleaned_full_pd_df[_c] = tf_all[_c].astype("float64").values
        # 记录一次：Pandas 层面的时间特征
        self._log_cov_stats("pd_full_after_timefeat",
                            cleaned_full_pd_df,
                            ["minute_sin","minute_cos","dow_sin","dow_cos","market_closed"],
                            is_tsdf=False)
        # market_closed 作为连续协变量（float）
        if "market_closed" in cleaned_full_pd_df.columns:
            cleaned_full_pd_df["market_closed"] = pd.to_numeric(
                cleaned_full_pd_df["market_closed"], errors="coerce"
            ).astype("float64")
        # 训练段 horizon_id=0（预测期再动态补 1..H）
        if "horizon_id" not in cleaned_full_pd_df.columns:
            cleaned_full_pd_df["horizon_id"] = np.int16(0)
        else:
            cleaned_full_pd_df["horizon_id"] = (
                cleaned_full_pd_df["horizon_id"].fillna(0).astype("int16")
            )
        # === NEW: 加入“放大短窗波动可辨性”的已知协变量（全部是过去信息） ===
        try:
            base_col = target_col_name.replace("_log_ret", "")  # high_log_ret→high / low_log_ret→low
            if raw_price_df is not None and base_col in raw_price_df.columns:
                _pr = (
                    raw_price_df[[self.item_id_col_for_ag, actual_ts_col_name_used, base_col]]
                    .sort_values([self.item_id_col_for_ag, actual_ts_col_name_used])
                    .copy()
                )
                # 过去 1m logret 与绝对值
                _pr["__log"] = np.log(pd.to_numeric(_pr[base_col], errors="coerce").astype("float64")).replace([-np.inf, np.inf], np.nan)
                _pr["feat_abslogret1"] = (
                    _pr.groupby(self.item_id_col_for_ag)["__log"].diff().abs().astype("float64")
                )
                # 过去 8m 实现波动（按 logret std * sqrt(8)）
                _pr["__r1"] = _pr.groupby(self.item_id_col_for_ag)["__log"].diff()
                _pr["feat_rvol8"] = (
                    _pr.groupby(self.item_id_col_for_ag)["__r1"]
                       .rolling(8, min_periods=3)
                       .std()
                       .reset_index(level=0, drop=True)
                       .pipe(lambda s: s * np.sqrt(8.0))
                       .astype("float64")
                )
                # 过去 8m 价差区间（高-低）：对 base_col 自身做 rolling range
                _pr["feat_range8"] = (
                    _pr.groupby(self.item_id_col_for_ag)[base_col]
                       .rolling(8, min_periods=3)
                       .apply(lambda a: float(np.nanmax(a) - np.nanmin(a)), raw=True)
                       .reset_index(level=0, drop=True)
                       .astype("float64")
                )
                _pr = _pr.drop(columns=["__log", "__r1"])
                # 合并到 cleaned_full_pd_df（行对齐）
                cleaned_full_pd_df = cleaned_full_pd_df.merge(
                    _pr[[self.item_id_col_for_ag, actual_ts_col_name_used,
                         "feat_abslogret1", "feat_rvol8", "feat_range8"]],
                    on=[self.item_id_col_for_ag, actual_ts_col_name_used],
                    how="left"
                )
                self.logger.info("[dynfeat] added feat_abslogret1 / feat_rvol8 / feat_range8 for base=%s", base_col)
        except Exception as _e:
            self.logger.warning("[dynfeat] failed: %s", _e)

        self._check_timestamp_continuity(
            cleaned_full_pd_df,
            actual_ts_col_name_used,
            freq='1min'
        )
        # 把“完整未缩放”DataFrame 转成 TSDF，后面直接用来抽协变量
        full_tsdf_unscaled = self._convert_pd_to_tsdf(
            cleaned_full_pd_df,
            self.item_id_col_for_ag,
            actual_ts_col_name_used,
        )
        # 统一 tz & dtype，避免后续 MultiIndex 交集对不上
        if full_tsdf_unscaled is not None and not full_tsdf_unscaled.empty:
            full_tsdf_unscaled.index = _normalize_multiindex_ts(full_tsdf_unscaled.index)
            # ★ 诊断：TSDF 层面的时间特征缺失/唯一值情况
            diag_cols = ["minute_sin", "minute_cos", "dow_sin", "dow_cos", "market_closed"]
            self._log_cov_stats("tsdf_full_unscaled", full_tsdf_unscaled, diag_cols, is_tsdf=True)
        if cleaned_full_pd_df is None or cleaned_full_pd_df.empty:
            self.logger.error(f"Unscaled pandas data loading failed for {target_col_name}. Skipping target.")
            return
        if not actual_ts_col_name_used or actual_ts_col_name_used not in cleaned_full_pd_df.columns:
            self.logger.error(f"Actual timestamp column name '{actual_ts_col_name_used}' as returned by DataLoader is not valid "
                              f"or not in the loaded DataFrame for target '{target_col_name}'. Skipping target.")
            return

        # ---------- START: 新增日志记录以检查特定特征 ----------
        feature_to_inspect = "top_100_percent_smooth_diff_1"
        self.logger.info(f"--- Inspecting feature: '{feature_to_inspect}' in 'cleaned_full_pd_df' (after CryptoDataLoader.load_cleaned_pandas_df) ---")
        if feature_to_inspect in cleaned_full_pd_df.columns:
            column_data = cleaned_full_pd_df[feature_to_inspect]
            self.logger.info(f"  Shape of cleaned_full_pd_df: {cleaned_full_pd_df.shape}")
            self.logger.info(f"  Feature '{feature_to_inspect}' - Data type: {column_data.dtype}")
            self.logger.info(f"  Feature '{feature_to_inspect}' - NaN count: {column_data.isnull().sum()}")
            self.logger.info(f"  Feature '{feature_to_inspect}' - Zero count (excluding NaN): {(column_data == 0).sum()}")
            
            unique_values = column_data.unique()
            num_unique_values = len(unique_values)
            self.logger.info(f"  Feature '{feature_to_inspect}' - Number of unique values (incl. NaN if present): {num_unique_values}")

            if num_unique_values < 10: # 如果唯一值不多，可以全部打印出来
                self.logger.info(f"  Feature '{feature_to_inspect}' - Unique values: {unique_values.tolist()}")
            else: # 否则打印前几个
                self.logger.info(f"  Feature '{feature_to_inspect}' - Unique values (first 10): {unique_values[:10].tolist()}")

            # 打印 .describe() 的信息
            # 为了避免日志过长，可以有选择地打印或格式化
            describe_output = column_data.describe().to_string().replace('\n', '\n  ') #美化多行输出
            self.logger.info(f"  Feature '{feature_to_inspect}' - Statistics:\n  {describe_output}")

            if column_data.isnull().all():
                self.logger.info(f"  Feature '{feature_to_inspect}' consists ENTIRELY of NaN values.")
            elif num_unique_values == 1 and not column_data.isnull().any():
                 self.logger.info(f"  Feature '{feature_to_inspect}' is CONSTANT with value: {unique_values[0]}.")
            elif column_data.nunique(dropna=True) == 1 and (column_data.dropna() == 0).all(): # 排除NaN后是否全为0
                 self.logger.info(f"  Feature '{feature_to_inspect}' (excluding NaNs) consists ENTIRELY of 0s.")
            elif (column_data.fillna(0) == 0).all(): # 如果填充NaN后，所有值都是0
                self.logger.info(f"  Feature '{feature_to_inspect}' becomes all zeros after filling NaNs with 0.")

            if column_data.std(ddof=0) == 0: # ddof=0 for population standard deviation
                self.logger.info(f"  Feature '{feature_to_inspect}' - Standard deviation is 0, indicating it's constant (or effectively constant after fillna in DataLoader).")
            else:
                self.logger.info(f"  Feature '{feature_to_inspect}' - Standard deviation is NOT 0, indicating variation in values.")
        else:
            self.logger.warning(f"  Feature '{feature_to_inspect}' not found in cleaned_full_pd_df.")
        self.logger.info(f"--- Finished inspecting feature: '{feature_to_inspect}' ---")
        # ---------- END: 新增日志记录 ----------

        # 2. 数据分割 (在未经缩放的 Pandas DataFrame 上进行)
        self.logger.info(f"Step 2: Preparing data splits from unscaled pandas data for target '{target_col_name}'...")
        train_pd_unscaled, calib_pd_unscaled, tuning_pd_unscaled, test_pd_unscaled = (
            self._prepare_data_splits_from_pd(
                cleaned_full_pd_df,
                actual_ts_col_name_used,
                current_pred_len,
                current_use_tuning,
                self.calib_num_windows,
            )
        )
        # Split 后再打一遍 Pandas 层面的时间特征日志（定位在 split 时是否变坏）
        for _tag, _df in [
            ("pd_train_split", train_pd_unscaled),
            ("pd_calib_split", calib_pd_unscaled if calib_pd_unscaled is not None else pd.DataFrame()),
            ("pd_test_split",  test_pd_unscaled  if test_pd_unscaled  is not None else pd.DataFrame()),
        ]:
            if _df is not None and not _df.empty:
                self._log_cov_stats(_tag, _df, ["minute_sin","minute_cos","dow_sin","dow_cos","market_closed"], is_tsdf=False)
        # === 精确定位：这 7 列到底为何会被忽略？（看 dtype/NaN/唯一值/方差）===
        suspect_cols = [
            "1m_cvolume","BTC_RV_5m","BTC_Return_Z_1m_30m",
            "Depth_Imbalance_Change_1m","Depth_Imbalance_Top",
            "Taker_Imbalance_1m","mom_1m",
        ]

        # NEW: 仅定位问题——在进入任何填充/插值/转换前，逐分片扫描 NaN/Inf 的具体行
        # NEW: 1m_cvolume 与 v1m / volume 的仿射（a·x+b）近似重复探针
        # 在被 AutoGluon 丢弃前，先量化它们的线性关系强度，给出 k、c、R²、最大相对误差
        try:
            pairs = [("v1m", "1m_cvolume"), ("volume", "1m_cvolume")]
            for keep, drop in pairs:
                if keep in train_pd_unscaled.columns and drop in train_pd_unscaled.columns:
                    a = pd.to_numeric(train_pd_unscaled[keep], errors="coerce")
                    b = pd.to_numeric(train_pd_unscaled[drop], errors="coerce")
                    m = a.notna() & b.notna()
                    n = int(m.sum())
                    if n < 100:
                        self.logger.info("[affine-dup] skip %s≈%s: too few overlap rows (%d).", drop, keep, n)
                        continue
                    # OLS（含截距）：b ≈ k·a + c
                    var_a  = float(np.var(a[m], ddof=0)) + 1e-12
                    cov_ab = float(np.cov(a[m], b[m], ddof=0)[0, 1])
                    k = cov_ab / var_a
                    c = float(b[m].mean() - k * a[m].mean())
                    pred = k * a[m] + c
                    ss_res = float(np.sum((b[m] - pred) ** 2))
                    ss_tot = float(np.sum((b[m] - b[m].mean()) ** 2)) + 1e-12
                    r2 = 1.0 - ss_res / ss_tot
                    denom = np.where(np.abs(b[m].values) > 1e-9, np.abs(b[m].values), 1e-9)
                    max_relerr = float(np.max(np.abs((b[m].values - pred.values)) / denom))
                    self.logger.warning("[affine-dup] %s ≈ %s: k=%.6g, c=%.6g, R2=%.12f, maxRelErr=%.3g, n=%d",
                                        drop, keep, k, c, r2, max_relerr, n)
        except Exception as e:
            self.logger.warning("[affine-dup] probe failed: %s", e)
        self.logger.info("Starting NaN/Inf audit (no cleaning, just locate rows)...")
        self._audit_nan_inf("train_pd_unscaled",  train_pd_unscaled,  actual_ts_col_name_used, self.item_id_col_for_ag)
        if calib_pd_unscaled is not None and not calib_pd_unscaled.empty:
            self._audit_nan_inf("calib_pd_unscaled",  calib_pd_unscaled,  actual_ts_col_name_used, self.item_id_col_for_ag)
        if tuning_pd_unscaled is not None and not tuning_pd_unscaled.empty:
            self._audit_nan_inf("tuning_pd_unscaled", tuning_pd_unscaled, actual_ts_col_name_used, self.item_id_col_for_ag)
        if test_pd_unscaled is not None and not test_pd_unscaled.empty:
            self._audit_nan_inf("test_pd_unscaled",   test_pd_unscaled,   actual_ts_col_name_used, self.item_id_col_for_ag)
        # —— 仅定位②：past covariates 零/近零方差审计（标准化易产生 NaN 的元凶）——
        # 不做任何清洗，只打印哪些列疑似有问题
        try:
            protected_cols = {
                self.item_id_col_for_ag,
                actual_ts_col_name_used,
                target_col_name,
                "horizon_id",
                # 已知协变量不计入 past cov
                *train_known_cov_names,
            }
            all_cols = [c for c in train_pd_unscaled.columns if c not in protected_cols]
            # 仅针对数值列做统计
            num_df = train_pd_unscaled[all_cols].apply(pd.to_numeric, errors="coerce")
            desc = num_df.describe().T  # index: 列名；含 'std','min','max'
            zero_std = desc.index[(desc["std"] == 0.0)].tolist()
            near_zero_std = desc.index[(desc["std"] > 0.0) & (desc["std"] < 1e-12)].tolist()
            self.logger.info(
                "[audit:past_cov] total_numeric=%d  zero_std=%d  near_zero_std=%d",
                num_df.shape[1], len(zero_std), len(near_zero_std)
            )
            if zero_std:
                self.logger.warning("[audit:past_cov] zero_std columns (first 30): %s", zero_std[:30])
            if near_zero_std:
                self.logger.warning("[audit:past_cov] near_zero_std columns (first 30): %s", near_zero_std[:30])
            # 打印一些可疑列的 min/max/nunique/head 以便进一步定位
            for c in (zero_std[:5] + near_zero_std[:5]):
                s = num_df[c]
                self.logger.warning(
                    "[audit:past_cov:%s] min=%.6g max=%.6g nunique(dropna)=%d head=%s",
                    c, float(s.min()), float(s.max()), int(s.nunique(dropna=True)), s.head(3).to_list()
                )
        except Exception as e:
            self.logger.warning("[audit:past_cov] failed: %s", e)

        # —— 仅定位③：MASE 的分母（季节性朴素误差）是否接近 0 ——
        try:
            y_train = pd.to_numeric(train_pd_unscaled[target_col_name], errors="coerce").reset_index(drop=True)
            lag = int(current_pred_len)
            denom = (y_train[lag:] - y_train.shift(lag)[lag:]).abs().mean()
            self.logger.info("[audit:MASE] naive seasonal MAE (lag=%d) = %.12g", lag, float(denom))
            if not np.isfinite(denom) or float(denom) == 0.0 or float(denom) < 1e-12:
                self.logger.warning("[audit:MASE] denominator is zero/near-zero → 可能触发度量或训练中的数值异常（疑似③）。")
        except Exception as e:
            self.logger.warning("[audit:MASE] failed: %s", e)

        if train_pd_unscaled.empty:
            self.logger.error(
                f"Unscaled train pandas data is empty for target '{target_col_name}'. "
                "Skipping training for this target."
            )
            return

    
        calib_data_tsdf = self._convert_pd_to_tsdf(
            calib_pd_unscaled, self.item_id_col_for_ag, actual_ts_col_name_used)
        # ─── 为还原价格准备「逐行」基准价 ────────────────────────────────
        #   · 对 test 中的 **每条 log-ret**，都找它自己 t₀ 的前1分钟价
        #   · 确保后续滚窗评估不再被一次性基准价“压扁”
        base_col = target_col_name.replace("_log_ret", "")     # 例：high_log_ret → high
        ref_price_series_per_row = None                        # MultiIndex → price
        if raw_price_df is not None and not raw_price_df.empty:
            # ① 只保留 price+ts+item_id 三列，方便 merge
            price_df = raw_price_df[[self.item_id_col_for_ag,
                                     actual_ts_col_name_used,
                                     base_col]].copy()

            # ② 将 ts 往后移 1 分钟，再跟 test log-ret 做一次左连接
            #    —— 这样就把 “t₀-1m 的真价” 对齐到 “t₀ 的 log-ret” 行上
            price_df[actual_ts_col_name_used] += pd.Timedelta(minutes=1)
            merged = (
                test_pd_unscaled[[self.item_id_col_for_ag, actual_ts_col_name_used]]
                .merge(price_df,
                       on=[self.item_id_col_for_ag, actual_ts_col_name_used],
                       how="left")
            )

            # ③ 重新变成 MultiIndex Series，供 evaluator.restore_price() 使用
            ref_price_series_per_row = pd.Series(
                merged[base_col].values,
                index=pd.MultiIndex.from_arrays(
                    [merged[self.item_id_col_for_ag],
                     merged[actual_ts_col_name_used]],
                    names=[self.item_id_col_for_ag, actual_ts_col_name_used],
                ),
                name="start_price",
            ).astype(float)

            self.logger.info(
                "[baseline:v2] row-wise baseline ready — rows=%d, "
                "min=%.2f  max=%.2f",
                ref_price_series_per_row.shape[0],
                ref_price_series_per_row.min(),
                ref_price_series_per_row.max(),
            )

        if test_pd_unscaled is None or test_pd_unscaled.empty:
             self.logger.warning(f"Unscaled test pandas data is empty for target '{target_col_name}'. Evaluation on test set will be skipped.")
        # Step 3 直接使用原数据
        train_pd_scaled   = train_pd_unscaled
        tuning_pd_scaled  = tuning_pd_unscaled
        test_pd_scaled    = test_pd_unscaled

        if train_pd_scaled.empty:

            self.logger.error(f"Scaled train pandas data is empty for target '{target_col_name}'. This might be due to "
                              "all feature columns being excluded or an issue in FeatureScaler. Skipping target.")
            return
        
        # 4. 将缩放后的 Pandas DataFrame 转换回 TimeSeriesDataFrame
        self.logger.info("Step 4: Converting scaled pandas data to TimeSeriesDataFrames...")
        train_data_tsdf = self._convert_pd_to_tsdf(train_pd_scaled, self.item_id_col_for_ag, actual_ts_col_name_used)
        tuning_data_tsdf = self._convert_pd_to_tsdf(tuning_pd_scaled, self.item_id_col_for_ag, actual_ts_col_name_used)
        test_data_tsdf = self._convert_pd_to_tsdf(
            test_pd_scaled,
            self.item_id_col_for_ag,
            actual_ts_col_name_used,
        )
        # 转成 TSDF 之后也打一次日志
        if train_data_tsdf is not None and not train_data_tsdf.empty:
            self._log_cov_stats("tsdf_train_after_convert", train_data_tsdf,
                                ["minute_sin","minute_cos","dow_sin","dow_cos","market_closed"], is_tsdf=True)

        # === 方案A：不把 feat_abslogret1/feat_rvol8/feat_range8 放入 known cov（仅作为 past cov 使用） ===
        required_covs = list(dict.fromkeys(train_known_cov_names or []))  # 保序去重
        if required_covs:
            missing_in_train = [c for c in required_covs
                                if c not in train_data_tsdf.columns]
            if missing_in_train:
                raise ValueError(f"{len(missing_in_train)} columns are missing from train_data: {missing_in_train}")

            # 统一 dtype → float64
            for _c in required_covs:
                try:
                    train_data_tsdf[_c] = pd.to_numeric(
                        train_data_tsdf[_c], errors="coerce"
                    ).astype("float64")
                except Exception as _e:
                    self.logger.warning("failed to cast %s to float64: %s", _c, _e)
            # 先做插值/前后向填充（保持 2 层 MultiIndex，不新增组键）
            try:
                train_data_tsdf[required_covs] = (
                    train_data_tsdf
                    .groupby(level=ITEM_ID_COL, group_keys=False)[required_covs]
                    .apply(lambda df: df.interpolate(limit_direction="both").bfill().ffill())
                )
            except Exception as _e:
                self.logger.warning("interpolate/fill on known covariates failed: %s", _e)
            # 如果发现某些时间特征在 TSDF 中“全缺失”，用索引的 timestamp 现算回填
            time_covs = [c for c in ["minute_sin","minute_cos","dow_sin","dow_cos"] if c in required_covs]
            if time_covs:
                nunq0 = (
                    train_data_tsdf
                    .groupby(level=ITEM_ID_COL)[time_covs]
                    .nunique(dropna=True)
                )
                all_missing = [c for c in time_covs if int(nunq0[c].max()) == 0]
                if all_missing:
                    self.logger.warning("[cov-fix] time cov all-missing detected in TRAIN, recompute from index: %s", all_missing)
                    train_data_tsdf = self._recompute_time_cov_in_tsdf(train_data_tsdf, all_missing)
                    # 回填后再做一次插值（以防万一）
                    try:
                        train_data_tsdf[all_missing] = (
                            train_data_tsdf
                            .groupby(level=ITEM_ID_COL, group_keys=False)[all_missing]
                            .apply(lambda df: df.interpolate(limit_direction="both").bfill().ffill())
                        )
                    except Exception as _e:
                        self.logger.warning("[cov-fix] re-interpolate failed: %s", _e)
                    # 打一下修复后的快照
                    self._log_cov_stats("tsdf_train_after_timecov_fix", train_data_tsdf, time_covs, is_tsdf=True)
            # 再做常量列检测（逐 item 判定）
            nunique_by_item = (
                train_data_tsdf
                .groupby(level=ITEM_ID_COL)[required_covs]
                .nunique(dropna=True)
            )
            const_covs = []
            for c in required_covs:
                # 如果是“全缺失（nunique==0）”，在上面已经尝试修复；这里仅当“确为常量（==1）”才剔除
                mx = int(nunique_by_item[c].max())
                if mx == 1:
                    const_covs.append(c)
            if const_covs:
                self.logger.warning("[diag] removing constant known covariates from TRAIN: %s", const_covs)
                train_known_cov_names = [c for c in train_known_cov_names if c not in const_covs]
            # 记录一下最终用于训练的 known cov（防止与期望不一致）
            self._log_cov_stats("tsdf_train_final_known_cov", train_data_tsdf, train_known_cov_names, is_tsdf=True)
        self.logger.info("Known covariates used for TRAIN: %s", train_known_cov_names)

        if train_data_tsdf is None or train_data_tsdf.empty:
            self.logger.error(f"Scaled train TimeSeriesDataFrame is empty or None for target '{target_col_name}'. Skipping.")
            return

        # 5. 初始化并使用 ModelTrainer 训练模型
        self.logger.info(f"Step 5: Initializing ModelTrainer for target '{target_col_name}'...")
        # --- NEW: 全局播种，确保 A/B/C 仅 batch_size 不同 ---
        if self.random_seed is not None:
            try:
                import random as _rnd
                import numpy as _np
                import os as _os
                _rnd.seed(self.random_seed)
                _np.random.seed(self.random_seed)
                _os.environ["PYTHONHASHSEED"] = str(self.random_seed)
                try:
                    import torch
                    torch.manual_seed(self.random_seed)
                    torch.cuda.manual_seed_all(self.random_seed)
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                    # 若需更强确定性（可能变慢）：
                    # torch.use_deterministic_algorithms(True)
                except Exception:
                    pass
            except Exception:
                self.logger.exception("Seeding failed (non-fatal).")
        # === NEW: 针对 high/low 目标，使用“极值8分钟MAE”作为 eval_metric（1.4.x 子类化）===


        model_trainer = ModelTrainer(
            target_column=target_col_name, 
            prediction_length=current_pred_len,
            eval_metric=current_eval_metric,
            path_to_save_predictor=f"{self.trainer_save_path_prefix}_{target_col_name}",
            known_covariates_names=train_known_cov_names,   # 训练时不包含 horizon_id
            random_seed=self.random_seed,                   # NEW
            enable_ensemble=self.enable_ensemble            # NEW
        )
        self.logger.info(f"Training model for target '{target_col_name}' using scaled data...")
        
        # 合并超参数: 特定目标的设置优先于通用设置
        final_hyperparameters = {}
        if self.hyperparameters_common: # 从通用配置开始（确保是深拷贝如果值是可变类型如dict）
            final_hyperparameters = {k: (v.copy() if isinstance(v, dict) else v) for k, v in self.hyperparameters_common.items()}

        specific_hps_from_config = specific_params.get("hyperparameters")
        if specific_hps_from_config:
            for model_key, model_specific_params in specific_hps_from_config.items():
                if model_key in final_hyperparameters and \
                   isinstance(final_hyperparameters[model_key], dict) and \
                   isinstance(model_specific_params, dict):
                    # 如果通用和特定都有这个模型的字典，则更新通用字典中的键
                    final_hyperparameters[model_key].update(model_specific_params)
                else:
                    # 否则，直接用特定的替换或添加
                    final_hyperparameters[model_key] = model_specific_params
        if not final_hyperparameters: # 如果最终为空字典，则设为None以便fit正确处理
            final_hyperparameters = None
            
        # ───────────────────────────────────────────────────────────
        # ① 允许 YAML 用“自定义后缀名”作为 key，例如 TemporalFusionTransformer_bigbatch_sqrt
        #    这里统一映射到基础模型名，并通过 ag_args.name 保留原名，且支持列表形式
        # ② 同时把 'ag.space.*' 字符串递归转换成真正的空间对象
        # ───────────────────────────────────────────────────────────
        def _process_hp_dict(hp_dict: dict) -> dict:
            new_hps = {}
            for hp_name, hp_value in hp_dict.items():
                if isinstance(hp_value, str) and hp_value.startswith("ag.space."):
                    self.logger.info(f"Attempting to convert HP string: '{hp_value}' for {hp_name}")
                    try:
                        # 修正正则：用 \. 而不是 \\.
                        real_match = re.match(r"ag\.space\.Real\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*log=(True|False|true|false)\s*\)\s*$", hp_value)
                        int_match  = re.match(r"ag\.space\.Int\(\s*([^,]+)\s*,\s*([^,]+)\s*\)\s*$", hp_value)
                        cat_match  = re.match(r"ag\.space\.Categorical\((.*)\)\s*$", hp_value)
                        if real_match:
                            low, high, log_s = real_match.groups()
                            new_hps[hp_name] = ag_space.Real(float(low), float(high), log=(str(log_s).lower()=="true"))
                        elif int_match:
                            low, high = int_match.groups()
                            new_hps[hp_name] = ag_space.Int(int(low), int(high))
                        elif cat_match:
                            vals_raw = cat_match.group(1)
                            vals = [s.strip() for s in vals_raw.split(",")]
                            proc = []
                            for v in vals:
                                vl = v.strip()
                                # 布尔 / None / 数字 / 字符串
                                if vl.lower() in ("true","false"):
                                    proc.append(vl.lower()=="true")
                                elif vl.lower() in ("none","null"):
                                    proc.append(None)
                                elif (vl.startswith("'") and vl.endswith("'")) or (vl.startswith('"') and vl.endswith('"')):
                                    proc.append(vl[1:-1])
                                else:
                                    try:
                                        # 尝试 int，再退到 float
                                        if re.fullmatch(r"[+-]?\d+", vl):
                                            proc.append(int(vl))
                                        else:
                                            proc.append(float(vl))
                                    except ValueError:
                                        proc.append(vl)
                            new_hps[hp_name] = ag_space.Categorical(*proc)
                        else:
                            new_hps[hp_name] = hp_value
                    except Exception:
                        self.logger.exception(f"HP string parse failed for {hp_name}='{hp_value}', keep raw.")
                        new_hps[hp_name] = hp_value
                else:
                    new_hps[hp_name] = hp_value
            return new_hps

        def _normalize_hp_keys(hps: dict) -> dict:
            # --- NEW: 简单的 distr_output 字符串→对象映射工具 ---
            # 支持的别名（大小写/符号不敏感）：
            #   gaussian / normal / gaussianoutput
            #   student_t / studentt / studenttoutput
            def _maybe_map_distribution(name_or_obj):
                if not isinstance(name_or_obj, str):
                    return name_or_obj

                key = re.sub(r"[^a-z]", "", name_or_obj.strip().lower())
                mapping = {
                    "normal": NormalOutput,
                    "gaussian": NormalOutput,       # 同义
                    "normaloutput": NormalOutput,
                    "gaussianoutput": NormalOutput,
                    "studentt": StudentTOutput,
                    "studenttoutput": StudentTOutput,
                }
                cls = mapping.get(key)
                return cls() if cls is not None else name_or_obj
            """把 *_{suffix} 的 key 归并到基础模型名下，并保留 ag_args.name。"""
            base_of = {
                "TemporalFusionTransformer_": "TemporalFusionTransformer",
                "PatchTST_": "PatchTST",
                "DeepAR_": "DeepAR",
            }
            out = {}
            for k, v in hps.items():
                base = None
                for prefix, base_name in base_of.items():
                    if k.startswith(prefix):
                        base = base_name
                        break
                if base is None:
                    # 不是自定义后缀名，直接按原模型名处理（也支持列表）
                    if isinstance(v, dict):
                        # 在进入 AutoGluon 之前，对 distr_output 做一次映射
                        v = dict(v)
                        if "distr_output" in v:
                            v["distr_output"] = _maybe_map_distribution(v["distr_output"])
                        out[k] = _process_hp_dict(v)
                    elif isinstance(v, list):
                        tmp = []
                        for d in v:
                            d = dict(d)
                            if "distr_output" in d:
                                d["distr_output"] = _maybe_map_distribution(d["distr_output"])
                            tmp.append(_process_hp_dict(d))
                        out[k] = tmp
                    else:
                        out[k] = v
                    continue
                # 自定义后缀 → 列表追加一个配置，并打上 ag_args.name
                cfg_in = v if isinstance(v, dict) else {}
                cfg_in = dict(cfg_in)
                if "distr_output" in cfg_in:
                    cfg_in["distr_output"] = _maybe_map_distribution(cfg_in["distr_output"])
                cfg = _process_hp_dict(cfg_in)
                cfg.setdefault("ag_args", {})["name"] = k
                out.setdefault(base, [])
                out[base].append(cfg)
            return out

        if isinstance(final_hyperparameters, dict) and final_hyperparameters:
            final_hyperparameters = _normalize_hp_keys(final_hyperparameters)
            # === NEW: 若 YAML 未指定，则为 DeepAR 补上更“保波动”的默认项 ===
            try:
                if "DeepAR" in final_hyperparameters:
                    def _inject_defaults(cfg):
                        if "distr_output" not in cfg:
                            cfg["distr_output"] = StudentTOutput()
                        if "scaling" not in cfg:
                            cfg["scaling"] = "std"
                        return cfg
                    if isinstance(final_hyperparameters["DeepAR"], list):
                        final_hyperparameters["DeepAR"] = [_inject_defaults(d) for d in final_hyperparameters["DeepAR"]]
                    elif isinstance(final_hyperparameters["DeepAR"], dict):
                        final_hyperparameters["DeepAR"] = _inject_defaults(final_hyperparameters["DeepAR"])
            except Exception as _e:
                self.logger.warning("[hps-default] DeepAR default inject failed: %s", _e)


        # --- NEW: 若没有任何搜索空间对象，则自动禁用 HPO，避免报错 ---
        def _has_search_space(obj) -> bool:
            if isinstance(obj, dict):
                return any(_has_search_space(v) for v in obj.values())
            if isinstance(obj, list):
                return any(_has_search_space(v) for v in obj)
            try:
                from autogluon.common.space import Space
                return isinstance(obj, Space)
            except Exception:
                return False

        # 先确定本次要不要做 HPO（目标级覆盖 > 全局）
        current_hyperparameter_tune_kwargs = specific_params.get(
            "hyperparameter_tune_kwargs", self.hyperparameter_tune_kwargs_common
        )
        # 再检查是否真的包含搜索空间
        has_space = _has_search_space(final_hyperparameters)
        if current_hyperparameter_tune_kwargs is not None and not has_space:
            self.logger.warning(
                "HPO 已开启，但未检测到任何搜索空间（ag.space.*）。将自动禁用本次 HPO。"
            )
            current_hyperparameter_tune_kwargs = None
        # 小提示：打印一下有哪些模型带了搜索空间
        try:
            models_with_space = []
            if isinstance(final_hyperparameters, dict):
                for _m, _cfg in final_hyperparameters.items():
                    if _has_search_space(_cfg):
                        models_with_space.append(_m)
            self.logger.info("[HPO] models_with_space=%s  hpo_enabled=%s",
                             models_with_space, current_hyperparameter_tune_kwargs is not None)
        except Exception:
            pass
        # —— 仅定位④：在 fit 前后记录 GPU 显存概况；捕获 OOM/NAN 关键字并打更明确的提示 ——
        try:
            try:
                import torch  # 局部导入，避免无 GPU 环境下报错
                if torch.cuda.is_available():
                    free, total = (0, 0)
                    try:
                        free, total = torch.cuda.mem_get_info()  # PyTorch 1.10+
                    except Exception:
                        pass
                    self.logger.info(
                        "[gpu] before fit: device=%s  free=%.2fGB  total=%.2fGB",
                        torch.cuda.get_device_name(0),
                        free / (1024**3), total / (1024**3)
                    )
            except Exception as _e:
                self.logger.debug("[gpu] probe failed: %s", _e)

            trained_predictor = model_trainer.train(
                train_data=train_data_tsdf, 
                tuning_data=tuning_data_tsdf if current_use_tuning else None,
                presets=current_fit_presets, 
                time_limit=current_fit_time_limit,
                hyperparameters=final_hyperparameters,
                hyperparameter_tune_kwargs=current_hyperparameter_tune_kwargs,
                num_val_windows=current_num_val_windows,
                refit_full=current_refit_full,
                refit_every_n_windows=current_refit_every_n_windows,   # ← NEW
                quantile_levels=current_quantile_levels,
            )
        except RuntimeError as e:
            msg = str(e).lower()
            if "out of memory" in msg or "cuda error: out of memory" in msg:
                self.logger.error("[diag:OOM] 捕获到 CUDA OOM（疑似④）。DeepAR 训练阶段显存不足。")
                try:
                    import torch
                    if torch.cuda.is_available():
                        self.logger.error("[diag:OOM] memory summary:\n%s", torch.cuda.memory_summary(abbreviated=True))
                except Exception:
                    pass
            if ("nan" in msg or "infs" in msg or "inf" in msg) and ("weight" in msg or "input" in msg or "loss" in msg):
               self.logger.error("[diag:NaN] 训练抛出含 NaN/Inf 的异常（高概率为②：某些 past cov 标准化导致）。请上看 [audit:past_cov]。")
            raise
        except Exception as e:
            # 其它异常也提示一下可能与②有关（仅定位用）
            _m = str(e).lower()
            if "nan" in _m or "inf" in _m:
               self.logger.error("[diag:NaN] 异常信息包含 NaN/Inf 关键词（疑似②）。参考 [audit:past_cov]。")
            raise

        if trained_predictor is None:
            self.logger.error(f"Model training failed for target '{target_col_name}'.")
            return

        # ---------- 训练完毕后：准备两份 known-cov ----------
        #
        # · known_cov_tsdf_test  ——  只覆盖 test horizon，供 Step 6 评估用  
        # · known_cov_tsdf_full  ——  覆盖整个数据区间（包含校准期 &
        #     每个滚动窗口的未来 horizon），供“校准器生成”里的
        #     predictor.predict() 使用
        # ---------------------------------------------
        known_cov_tsdf_test: TimeSeriesDataFrame | None = None
        known_cov_tsdf_full: TimeSeriesDataFrame | None = None
        if current_known_cov_names:

            def _compose_known_cov(
                hist_tsdf: TimeSeriesDataFrame,
                cov_names: list[str],
                predictor: TimeSeriesPredictor,
                full_tsdf_raw: TimeSeriesDataFrame,
            ) -> TimeSeriesDataFrame:
                """用 *真实* 数据补齐未来 horizon，并追加 horizon_id。"""
                future_df  = predictor.make_future_data_frame(hist_tsdf)
                future_idx = pd.MultiIndex.from_arrays(
                    [future_df[ITEM_ID_COL], future_df[TIMESTAMP_COL]],
                    names=[ITEM_ID_COL, TIMESTAMP_COL],
                )

                # 未来：从全量 raw 里按索引 reindex（含我们在上面加到 raw 的时间特征）
                cov_future = full_tsdf_raw.loc[:, cov_names].reindex(future_idx)
                cov_hist   = hist_tsdf.loc[:, cov_names]
                # 追加 horizon_id：未来步 1..prediction_length；历史置 0
                if "horizon_id" in cov_names:
                    h = future_df.groupby(ITEM_ID_COL).cumcount().values + 1
                    h = pd.Series(h, index=future_idx, name="horizon_id").astype("int16")
                    cov_future = cov_future.copy()
                    cov_future["horizon_id"] = h
                    if "horizon_id" not in cov_hist.columns:
                        cov_hist = cov_hist.copy()
                        cov_hist["horizon_id"] = 0
                out = pd.concat([cov_hist, cov_future]).sort_index()
                # 打日志：未来段的缺失率与样本量
                try:
                    fut_only = out.loc[future_idx, cov_names]
                    na_r = {k: float(v) for k, v in fut_only.isna().mean().to_dict().items()}
                    if any(v > 0.0 for v in na_r.values()):
                        self.logger.warning(
                            "[kcov-missing] future rows=%d  na_rate=%s",
                            fut_only.shape[0],
                            {k: round(v, 4) for k, v in na_r.items()},
                        )
                    else:
                        # 无缺失时不刷屏；如需可见，改为 INFO
                        self.logger.debug(
                            "[kcov-ok] future rows=%d  all_na_rate=0", fut_only.shape[0]
                        )
                except Exception as e:
                    self.logger.debug("[kcov] stats failed: %s", e)
                return out

            # ① 只覆盖 test horizon → 评估用
            # 只传“训练时真正使用的 known cov” + 可选 horizon_id
            predict_cov_cols = list(train_known_cov_names)
            if "horizon_id" in predict_known_cov_names:
                predict_cov_cols = predict_cov_cols + ["horizon_id"]
            known_cov_tsdf_test = _compose_known_cov(
                test_data_tsdf,
                predict_cov_cols,   # 预测时的协变量（含 horizon_id）
                trained_predictor,
                full_tsdf_unscaled,
            )

            # ② 全量（hist）→ 校准滚动预测用的底座（不含 horizon_id）
            _names_wo_hid = [c for c in predict_known_cov_names if c != "horizon_id"]
            known_cov_tsdf_full = None
            if _names_wo_hid:
                known_cov_tsdf_full = full_tsdf_unscaled.loc[:, _names_wo_hid]
        # ────────────────────────────────────────────────
        #  NEW: 支持多校准器 (点 / 分位) + horizon_slice
        # ────────────────────────────────────────────────
        calib_cfgs: dict[str, dict] = specific_params.get("calibrators", {})
        is_point_forecast = current_quantile_levels is None

        # ① 先一次性为 *所有模型* 生成 rolling-origin 预测，避免循环里重复 predict
        need_calibration = bool(calib_cfgs) and calib_data_tsdf is not None
        # ── 统一的 horizon_slice，用于生成 y_pred_full_per_model ──────────────────
        if calib_cfgs:
            _global_slice_s0 = min(
                int(c.get("horizon_slice", [1, 1])[0]) for c in calib_cfgs.values()
            )
            _global_slice_s1 = max(
                int(c.get("horizon_slice", [1, current_pred_len])[1])
                for c in calib_cfgs.values()
            )
        else:  # 没显式配置 → 保留完整 horizon
            _global_slice_s0, _global_slice_s1 = 1, current_pred_len
        _global_slice_idx = slice(_global_slice_s0 - 1, _global_slice_s1)

        y_pred_full_per_model: dict[str, TimeSeriesDataFrame] = {}
        y_pred_h_per_model: dict[str, pd.Series] = {}   # ← NEW: 记录每条预测对应的 horizon(1..H)

        if need_calibration:
            for _model_name in trained_predictor.model_names():
                preds_list = []
                h_list = []  # ← NEW
                for k in range(self.calib_num_windows):
                    steps_from_end = current_pred_len + k*self.calib_num_stride

                    # 🔸【方法 B】额外保留前 1 分钟——给
                    #   _p_raw_from_rr() 里的 y_true.shift(1) 留前值
                    keep = steps_from_end - 1        # ≥0（pred-len ≥ 1）
                    calib_slice_tsdf = (
                        calib_data_tsdf
                        .groupby(level=ITEM_ID_COL, group_keys=False)
                        .apply(lambda df: df.iloc[:-keep] if steps_from_end else df)
                    )

                    # 为每个滚窗动态补齐未来 cov（包含 horizon_id）
                    _kcov = _compose_known_cov(
                        calib_slice_tsdf,
                        predict_cov_cols,  # 预测阶段的协变量（含 horizon_id）
                        trained_predictor,
                        full_tsdf_unscaled,
                    )
                    single_pred = trained_predictor.predict(
                        calib_slice_tsdf,
                        model=_model_name,
                        known_covariates=_kcov,
                        use_cache=False,
                    )

                    # 先裁剪到全局 horizon（避免在 TSDF 上用 groupby.apply 返回 Series）
                    _pos = single_pred.groupby(level=ITEM_ID_COL).cumcount()        # 0..H-1
                    _mask = (_pos >= (_global_slice_s0 - 1)) & (_pos < _global_slice_s1)
                    single_pred_slice = single_pred.loc[_mask]

                    # 为该切片生成 1..H 的 horizon 序号（同样避免 apply）
                    h_this = _pos.loc[_mask] - (_global_slice_s0 - 1) + 1
                    h_this = h_this.astype(int)
                    # 与切片后的预测对齐索引/名称
                    h_this.index = single_pred_slice.index
                    h_this.name = "h"
                    h_list.append(h_this)
                    preds_list.append(single_pred_slice)
                # ★ 把当前模型全部窗口拼起来，存入 dict
                y_pred_full_per_model[_model_name] = pd.concat(preds_list).sort_index()
                y_pred_h_per_model[_model_name]    = pd.concat(h_list).sort_index()
        # ───────────────────────────────────────────────────────────────
        # NEW(固定目录+时机修复)：生成并注册 “值域校准器”（仅点预测）
        # - 总是把 pkl 放在 CALIB_BASE_DIR （默认 /home/ubuntu/autogluon/models）
        # - 若未配置概率校准器，也会主动生成一次滚动预测供值域校准使用
        # ───────────────────────────────────────────────────────────────
        try:
            value_tpl = (self.eval_value_calibrator_tpl
                         if self.eval_value_calibrator_tpl is not None
                         else self.eval_calibrator_tpl)  # 兼容旧字段
            value_pkl_base_cfg = specific_params.get("value_calibrator_pkl_path")  # 只取名字，忽略目录
            if is_point_forecast and value_tpl and value_pkl_base_cfg:
                if not y_pred_full_per_model:
                    self.logger.info("[value-calib] warmup predicts for value calibrator...")
                    try:
                        _model_list = trained_predictor.leaderboard(silent=True)["model"].tolist()
                    except Exception:
                        _model_list = trained_predictor.model_names()
                    for _model_name in _model_list:
                        preds_list = []
                        for k in range(self.calib_num_windows):
                            steps_from_end = current_pred_len + k*self.calib_num_stride
                            keep = steps_from_end - 1
                            calib_slice_tsdf = (
                                calib_data_tsdf
                                .groupby(level=ITEM_ID_COL, group_keys=False)
                                .apply(lambda df: df.iloc[:-keep] if steps_from_end else df)
                            )
                            # 未来协变量：与上面保持一致（含 horizon_id）
                            _kcov = _compose_known_cov(
                                calib_slice_tsdf,
                                predict_cov_cols,
                                trained_predictor,
                                full_tsdf_unscaled,
                            )
                            single_pred = trained_predictor.predict(
                                calib_slice_tsdf,
                                model=_model_name,
                                known_covariates=_kcov,
                                use_cache=False,
                            )
                            # 使用 cumcount + 布尔掩码裁剪全局 horizon，避免 TSDF.apply
                            _pos = single_pred.groupby(level=ITEM_ID_COL).cumcount()
                            _mask = (_pos >= (_global_slice_s0 - 1)) & (_pos < _global_slice_s1)
                            single_pred_slice = single_pred.loc[_mask]
                            preds_list.append(single_pred_slice)
                        y_pred_full_per_model[_model_name] = pd.concat(preds_list).sort_index()

                base_name = Path(value_pkl_base_cfg).name
                for _model_name, _pred_tsdf in y_pred_full_per_model.items():
                    safe_m = _model_name.replace("/", "_").replace("\\", "_")
                    if "mean" not in _pred_tsdf.columns:
                        self.logger.info("[value-calib] %s has no 'mean' column, skip.", safe_m)
                        continue
                    # 组装 (item_id,timestamp,mean,h) 与真值对齐
                    y_pred_mean = _pred_tsdf["mean"].copy()
                    idx_common = y_pred_mean.index.intersection(full_tsdf_unscaled.index)
                    if idx_common.empty:
                        self.logger.warning("[value-calib] %s no index overlap, skip.", safe_m)
                        continue
                    # 先把 mean / h / y_true 对齐到完全相同的 MultiIndex
                    H_slice = int((_global_slice_s1 - _global_slice_s0 + 1))
                    h_series = y_pred_h_per_model.get(_model_name)
                    if h_series is None:
                        # 兜底：以窗口片长取模恢复到 1..H
                        tmp = y_pred_mean.reset_index()
                        tmp["pos"] = tmp.groupby(ITEM_ID_COL).cumcount()
                        tmp["h"] = (tmp["pos"] % H_slice) + 1
                        h_series = pd.Series(tmp["h"].values,
                                             index=pd.MultiIndex.from_arrays(
                                                 [tmp[ITEM_ID_COL].values, tmp[TIMESTAMP_COL].values],
                                                 names=[ITEM_ID_COL, TIMESTAMP_COL]),
                                             name="h")
                    # 仅取有真实值的公共索引
                    y_pred_mean_c = y_pred_mean.loc[idx_common]
                    h_c           = h_series.loc[idx_common].astype(int)
                    y_true_c      = full_tsdf_unscaled[target_col_name].loc[idx_common].astype("float64")
                    df_xy = (pd.DataFrame({"mean": y_pred_mean_c.values,
                                           "h":   h_c.values,
                                           "y_true": y_true_c.values},
                                          index=idx_common)
                               .reset_index())
                    # 若模板包含 {h} → 分别对每个 horizon 拟合与注册；否则全局一次
                    if "{h" in value_tpl:
                        H_done = 0
                        for h, sub in df_xy.groupby("h", sort=True):
                            xg = sub["mean"].to_numpy(dtype="float64", copy=False)
                            yg = sub["y_true"].to_numpy(dtype="float64", copy=False)
                            good = np.isfinite(xg) & np.isfinite(yg)
                            if int(good.sum()) < 50:
                                self.logger.warning("[value-calib] %s h=%s not enough samples: %d < 50, skip.",
                                                    safe_m, int(h), int(good.sum()))
                                continue
                            xg = xg[good]; yg = yg[good]
                            a, b = np.polyfit(xg, yg, 1)
                            slope_min = float(specific_params.get("value_calib_min_slope", 1.0))
                            if not np.isfinite(a):
                                a = slope_min
                            a = max(a, slope_min)
                            b = float(yg.mean() - a * xg.mean())
                            aff = _AffineCalibrator(a, b)
                            try:
                                std_before = float(np.std(xg)); std_after = float(np.std(aff.predict(xg)))
                                self.logger.info("[value-calib:affine] %s h=%d: a=%.6g b=%.6g std_before=%.6g std_after=%.6g ratio=%.3f",
                                                 safe_m, int(h), a, b, std_before, std_after, (std_after/(std_before+1e-12)))
                            except Exception:
                                pass
                            out_path = (CALIB_BASE_DIR / base_name).with_name(
                                f"{Path(base_name).stem}__{safe_m}__h{int(h)}{Path(base_name).suffix}"
                            )
                            out_path.parent.mkdir(parents=True, exist_ok=True)
                            with out_path.open("wb") as fh:
                                pickle.dump(aff, fh)
                            CalibratorRegistry.register_pickle(value_tpl.format(model=safe_m, h=int(h)), str(out_path))
                            H_done += 1
                        self.logger.info("[value-calib] fitted & saved per-horizons for %s → %d horizons",
                                         safe_m, H_done)
                    else:
                        # 全局一次（不分 h）
                        xg = df_xy["mean"].to_numpy(dtype="float64", copy=False)
                        yg = df_xy["y_true"].to_numpy(dtype="float64", copy=False)
                        good = np.isfinite(xg) & np.isfinite(yg)
                        if int(good.sum()) < 50:
                            self.logger.warning("[value-calib] %s not enough samples: %d < 50, skip.",
                                                safe_m, int(good.sum()))
                            continue
                        xg = xg[good]; yg = yg[good]
                        a, b = np.polyfit(xg, yg, 1)
                        slope_min = float(specific_params.get("value_calib_min_slope", 1.0))
                        if not np.isfinite(a):
                            a = slope_min
                        a = max(a, slope_min)
                        b = float(yg.mean() - a * xg.mean())
                        aff = _AffineCalibrator(a, b)
                        try:
                            std_before = float(np.std(xg)); std_after = float(np.std(aff.predict(xg)))
                            self.logger.info("[value-calib:affine] %s: a=%.6g b=%.6g std_before=%.6g std_after=%.6g ratio=%.3f",
                                             safe_m, a, b, std_before, std_after, (std_after/(std_before+1e-12)))
                        except Exception:
                            pass
                        out_path = (CALIB_BASE_DIR / base_name).with_name(
                            f"{Path(base_name).stem}__{safe_m}{Path(base_name).suffix}"
                        )
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        with out_path.open("wb") as fh:
                            pickle.dump(aff, fh)
                        CalibratorRegistry.register_pickle(value_tpl.format(model=safe_m), str(out_path))
                        self.logger.info("[value-calib] fitted & saved for %s → %s (registered as '%s')",
                                         safe_m, out_path, value_tpl.format(model=safe_m))

            else:
                self.logger.info("[value-calib] skip fitting (point=%s, tpl=%s, base=%s)", is_point_forecast, value_tpl, value_pkl_base_cfg)
        except Exception as _e:
            self.logger.warning("[value-calib] fit/register failed: %s", _e)

        for model_name, y_pred_full in y_pred_full_per_model.items():
            # 把 “模型名中的任何路径分隔符” 换成下划线，防止非法文件名
            safe_model_name = model_name.replace("/", "_").replace("\\", "_")
            for key, cfg in calib_cfgs.items():
                #   ── 1) 点/分位筛选 ──
                is_cfg_quantile = "quantile_key" in cfg
                if is_point_forecast and is_cfg_quantile:
                    continue        # 当前是点模型，跳过分位校准器
                if (not is_point_forecast) and (not is_cfg_quantile):
                    continue        # 当前是分位模型，跳过点校准器

                # 拼接新名字:  <cfg.name>__<model_name>
                calib_name = f"{cfg['name']}__{safe_model_name}"
                if calib_name in self._calibrators_fitted:
                    continue        # 已拟合 / 已加载

                # 统一把 pkl 落到 CALIB_BASE_DIR（忽略配置里给的目录，只保留文件名）
                orig_name = Path(cfg["pkl_path"]).name
                calib_path = (CALIB_BASE_DIR / orig_name).with_name(
                    f"{Path(orig_name).stem}__{safe_model_name}{Path(orig_name).suffix}"
                )
                if calib_path.exists():
                    self.logger.info("Calibrator %s already on disk, skip fit.", calib_name)
                    CalibratorRegistry.register_pickle(calib_name, str(calib_path))
                    self._calibrators_fitted.add(calib_name)
                    continue

                #   ── 2) 取预测 & 真值 (支持 horizon_slice) ──
                s0, s1 = map(int, cfg.get("horizon_slice", [1, self.prediction_length]))
                if is_point_forecast:
                    y_pred = y_pred_full["mean"]
                else:
                    q_key = float(cfg["quantile_key"])
                    col   = _pick_quantile_col(list(y_pred_full.columns), q_key)
                    y_pred = y_pred_full[col]

                # ✨ 关键：按每个校准器自己的 horizon_slice 再切一次
                y_pred = (
                    y_pred.groupby(level=ITEM_ID_COL, group_keys=False)
                          .apply(lambda s: s.iloc[s0-1:s1])
                )
                
                # ① 归一化索引，然后取交集
                y_pred.index = _normalize_multiindex_ts(y_pred.index)
                common_idx = y_pred.index.intersection(full_tsdf_unscaled.index)
                if common_idx.empty:
                    self.logger.warning("No overlap for calibrator %s, skip.", calib_name)
                    continue

                # ① 当前真值
                y_true_cur = full_tsdf_unscaled[target_col_name].loc[common_idx]

                # --- NEW : 把 y_true 同步缩放到与 y_pred 相同的标准化空间 ---
            

                # ② 构造「前 1 分钟」索引并取值（若不存在则为 NaN）
                idx_prev_1m = common_idx.map(
                    lambda tup: (tup[0], tup[1] - pd.Timedelta(minutes=1))
                )
                y_true_prev = full_tsdf_unscaled[target_col_name].reindex(idx_prev_1m)
   

                # ③ 将 prev + cur 拼接并排序 → 使 shift(1) 有前值
                y_true = pd.concat([y_true_prev, y_true_cur]).sort_index()

                # ④ 为了对齐，新建一个带 NaN 的 y_pred_prev，再拼接回去
                y_pred_prev = pd.Series(
                    data=np.nan, index=idx_prev_1m, name=y_pred.name
                )
                y_pred = pd.concat([y_pred_prev, y_pred]).sort_index()

                #   ── 3) 构造 label & p_raw （并过滤无效样本）──
                if is_point_forecast:
                    # 先用“显式有效对”做命中，再计算 p_raw；二者分别过滤
                    valid_pair = y_pred.notna() & y_true.notna()
                    y_hit_full = np.where(valid_pair.values,
                                          (y_pred > y_true).astype(float).values,
                                          np.nan)
                    p_raw_full = _p_raw_from_rr(y_pred, y_true)      # (N,)
                    good = np.isfinite(p_raw_full) & np.isfinite(y_hit_full)
                    p_raw, y_hit = p_raw_full[good], y_hit_full[good]
                else:
                    # 分位校准: hit = (y_true <= y_pred_q)
                    valid_pair = y_pred.notna() & y_true.notna()
                    y_hit_full = np.where(valid_pair.values,
                                          (y_true <= y_pred).astype(float).values,
                                          np.nan)
                    p_raw_full = y_pred.values.astype("float64")
                    good = np.isfinite(p_raw_full) & np.isfinite(y_hit_full)
                    p_raw, y_hit = p_raw_full[good], y_hit_full[good]
              
                # ───────────── ① DEBUG DUMP for F1-4M / F1-8M ──────────────
                # 仅对名字以 “f1_4m” 或 “f1_8m” 结尾的校准器执行
                if cfg["name"].endswith(("f1_4m", "f1_8m")):
                    # 建立一个 DataFrame：y_pred / y_true / diff
                    dump_df = pd.DataFrame(
                        {
                            "y_pred": y_pred.loc[good].values,
                            "y_true": y_true.loc[good].values,
                        },
                        index=y_pred.loc[good].index,          # MultiIndex
                    )
                    dump_df["diff"] = dump_df["y_pred"] - dump_df["y_true"]

                    #   —— 新增：同时打印 y_pred 与 y_true —— 
                    self.logger.info(
                        "[dump-%s] y_pred / y_true head(10):\n%s",
                        cfg["name"],
                        dump_df[["y_pred", "y_true"]].head(10).to_string(),
                    )

                    # self.logger.info("[dump-%s] FULL-y_pred:\n%s",
                    #                 cfg["name"], dump_df["y_pred"].to_string())
                    # self.logger.info("[dump-%s] FULL-y_true:\n%s",
                    #                 cfg["name"], dump_df["y_true"].to_string())



                # ────────────────────────────────────────────────────────────

                self.logger.info(
                    "[calib-debug] %s/%s: y_pred rows=%d, y_true rows=%d, common=%d, finite=%d",
                    calib_name, model_name,
                    len(y_pred_full), len(full_tsdf_unscaled[target_col_name]),
                    len(common_idx), len(p_raw)
                )
                if len(p_raw) < 20:
                    self.logger.warning("Too few samples for %s, skip.", calib_name)
                    continue
                
                iso = IsotonicRegression(out_of_bounds="clip").fit(p_raw, y_hit)
                calib_path.parent.mkdir(parents=True, exist_ok=True)
                with calib_path.open("wb") as fh:
                    pickle.dump(iso, fh)

                CalibratorRegistry.register_pickle(calib_name, str(calib_path))
                self._calibrators_fitted.add(calib_name)
                self.logger.info("Calibrator %s saved → %s", calib_name, calib_path)

        # 6. 初始化并使用 ModelEvaluator 评估模型，以获取更贴近上线推理的测试结果
        self.logger.info(f"Step 6: Evaluating model for target '{target_col_name}' to get results closer to online inference...")
        # ── 概率/值域校准模板（分开传入） ─────────────────────────────
        # 值域：只用显式配置（或旧字段回退）；默认不自动套用，避免把 Isotonic 用到回报上
        value_calib_tpl_for_eval = (
            self.eval_value_calibrator_tpl
            if self.eval_value_calibrator_tpl is not None
            else self.eval_calibrator_tpl
        )
        # 概率：若未显式配置，给点预测模型自动挑一个 Isotonic（f1_8m 优先）
        prob_calib_tpl_for_eval  = self.eval_prob_calibrator_tpl
        # 若为分位模型，暂时禁用概率校准，避免与点预测 rr→p_raw 逻辑混用
        if current_quantile_levels is not None:
            prob_calib_tpl_for_eval = None
        else:
            try:
                if prob_calib_tpl_for_eval is None and calib_cfgs:
                    # 仅挑“概率型”校准器（没有 quantile_key 的），并倾向 f1_8m
                    prob_names = [cfg["name"] for cfg in calib_cfgs.values() if "quantile_key" not in cfg]
                    prob_names = sorted(
                        prob_names,
                        key=lambda n: (0 if str(n).endswith("f1_8m") else 1, str(n))
                    )
                    if prob_names:
                        prob_calib_tpl_for_eval = f"{prob_names[0]}__{{model}}"
                        self.logger.info("[eval-calib] picked prob-calibrator template (auto): %s",
                                         prob_calib_tpl_for_eval)
            except Exception as _e:
                self.logger.warning("[eval-calib] auto-pick(prob) failed: %s (fallback to no prob calibration)", _e)
                prob_calib_tpl_for_eval = None

        # 评估前：按模板为“展开后的名字”批量注册别名（方案二核心）
        try:
            self._register_eval_calibrator_aliases(
                model_names=self._collect_model_names(trained_predictor),
                pred_len=current_pred_len,
                prob_tpl=prob_calib_tpl_for_eval,
                value_tpl=value_calib_tpl_for_eval,
                calib_cfgs=calib_cfgs,
                value_base_pkl=specific_params.get("value_calibrator_pkl_path"),
            )
        except Exception as _e:
            self.logger.warning("[CalibAlias] 批量注册别名失败：%s", _e)

        model_evaluator = ModelEvaluator(
            scaler_stats=None,
            prob_calibrator_name_tpl=prob_calib_tpl_for_eval,    # 概率校准（Brier/LogLoss/ECE）
            # 对点预测也启用“值域校准器”（affine_*），以贴近 2~8 分钟极值
            value_calibrator_name_tpl=value_calib_tpl_for_eval,
            calibrator_clip=False
        )
        if test_data_tsdf is not None and not test_data_tsdf.empty:
            # ─────────────────────────────────────────────────────────
            # ★ 预判预测类型 → 决定评估指标
            #   - 点预测:   quantile_levels is None  → MAE / RMSE
            #   - 分位预测: quantile_levels 非空   → mean_wQuantileLoss
            is_quantile       = trained_predictor.quantile_levels is not None
            metrics_for_eval = ["mean_wQuantileLoss"] if is_quantile else ["MAE", "RMSE"]
            # 提前拿到 primary metric，避免在没有 best model 时变量未定义
            primary_metric_obj = trained_predictor.eval_metric
            # === 评估 1: 对最终选定的最佳模型进行详细、独立的评估 ===
            # 目的是获取您最可能部署的那个模型的全面性能指标。
            model_to_evaluate_in_detail = trained_predictor.model_best 
            if model_to_evaluate_in_detail:
                self.logger.info(f"Performing detailed evaluation for the primary model ({model_to_evaluate_in_detail}) on test data (forcing fresh computation)...")
                if primary_metric_obj.name.upper() not in [
                    m.upper() for m in metrics_for_eval
                ]:
                    metrics_for_eval.append(primary_metric_obj.name)
                

                eval_out = model_evaluator.evaluate_model(
                    predictor=trained_predictor,
                    test_data=test_data_tsdf,
                    model=model_to_evaluate_in_detail,
                    metrics_to_evaluate=list(set(metrics_for_eval)),
                    use_cache=False,                  
                    roll_windows=self.test_num_windows,
                    roll_step=current_pred_len,
                    restore_price_mae=True,
                    row_wise_ref_price=ref_price_series_per_row,  
                    known_covariates=known_cov_tsdf_test,   
                )
                if eval_out is None:
                    self.logger.error("evaluate_model() failed – skip detailed metrics logging.")
                else:
                    metrics_best, last_window_df = eval_out
            else:
                self.logger.warning("No best model determined by predictor. Skipping detailed single-model evaluation.")

            # === 评估 2: 对所有模型进行独立的、全面的逐个评估，以获取真实的测试集 MAE ===
            # 这是为了得到每个模型在全面评估下的表现，更贴近上线。
            self.logger.info(f"Performing comprehensive per-model evaluation for {target_col_name} on test data (forcing fresh computation)...")
            
            # === 评估 2: 全模型逐个评估 ===
            metrics_for_comprehensive_report = metrics_for_eval[:1]  # 取主要指标
            if primary_metric_obj.name.upper() not in [
                m.upper() for m in metrics_for_comprehensive_report
            ]:
                metrics_for_comprehensive_report.append(primary_metric_obj.name)
            
            # 调用 ModelEvaluator 中新增的、使用 predictor.evaluate() 的方法
            comprehensive_scores_df = model_evaluator.get_per_model_comprehensive_scores(
                predictor=trained_predictor,
                test_data=test_data_tsdf,
                metrics=list(set(metrics_for_comprehensive_report)),
                use_cache=False,
                roll_windows=self.test_num_windows,
                roll_step=current_pred_len,
                known_covariates=known_cov_tsdf_test,
            )
            self.logger.info(
                "[eval] test_data_tsdf range: %s → %s  rows=%d",
                test_data_tsdf.index.get_level_values(TIMESTAMP_COL).min(),
                test_data_tsdf.index.get_level_values(TIMESTAMP_COL).max(),
                len(test_data_tsdf),
            )
            if comprehensive_scores_df is not None and not comprehensive_scores_df.empty:
                self.logger.info(f"Comprehensive per-model scores (use_cache=False):\n{comprehensive_scores_df.to_string()}")

        else:
            self.logger.warning(f"Scaled test data for target '{target_col_name}' is empty or None. Skipping test set evaluation in Step 6.")

        self.logger.info(f"--- Pipeline for Target: {target_col_name} (Step 6 Evaluation Focus) finished ---")




    def run_all_targets(self):
        if not self.targets_to_train:
            self.logger.warning("No targets specified in config. Nothing to run.")
            return

        self.logger.info(f"Starting pipeline for targets: {self.targets_to_train}")
        first_run_scaler_fit_done = False  # 占位（保持后续逻辑兼容）
        for target_name in self.targets_to_train: # 现在可以正确处理多个目标
            self.run_target_pipeline(target_name, is_scaler_fit_mode=False)
                
        self.logger.info("All target pipelines finished.")


if __name__ == '__main__':
    # 基础日志配置
    logging.basicConfig(level=logging.INFO,
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    main_logger = logging.getLogger(__name__)
    #HIGH价格
    #CONFIG_FILE_PATH = "/home/ubuntu/autogluon/config/config.yaml" 
    #LOW价格
    CONFIG_FILE_PATH = "/home/ubuntu/autogluon/config/config.low.yaml" 
    os.environ["RAY_DISABLE_USAGE_STATS"] = "1"
    try:
        pipeline = AutogluonTrainingPipeline(config_path=CONFIG_FILE_PATH)
        pipeline.run_all_targets()
        main_logger.info("主训练流程执行完毕。")
    except ValueError as ve: # 通常是配置问题
        main_logger.error(f"因配置或数据问题导致 Pipeline 失败: {ve}", exc_info=True)
    except ImportError as ie:
        main_logger.error(f"导入模块错误: {ie}", exc_info=True)
    except Exception as e:
        main_logger.error(f"执行 AutoGluon Pipeline 时发生未处理的异常: {e}", exc_info=True)

