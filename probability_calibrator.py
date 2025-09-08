# -*- coding: utf-8 -*-
"""
Simple runtime registry for probability calibrators.
目前仅支持离线训练好并序列化到 .pkl 的 Isotonic / Beta‑Binomial 校准器。
"""
from __future__ import annotations

import pickle, os, logging
import math
import numpy as np
from typing import Callable, Dict, Any
try:
    # 仅用于 isinstance 判定，更稳
    from sklearn.isotonic import IsotonicRegression as _SkIso
except Exception:
    _SkIso = None

logger = logging.getLogger(__name__)


class CalibratorRegistry:
    _registry: Dict[str, Callable[[float, Dict[str, Any]], float]] = {}
    @classmethod
    def is_registered(cls, name: str) -> bool:
        return name in cls._registry
    
    @staticmethod
    def _is_prob_name(name: str) -> bool:
        """根据命名习惯粗分‘概率型’校准器，用于默认裁剪到[0,1]。
        规则尽量宽松：前缀 pcal_ / qXX_ / 名字里含 quantile/prob。"""
        n = (name or "").lower()
        return n.startswith(("pcal_", "q")) or ("quantile" in n) or ("prob" in n)

    # ---- public api -------------------------------------------------------
    @classmethod
    def register_pickle(cls, name: str, pkl_path: str) -> None:
        """在启动阶段调用；若文件缺失则回退空校准器。"""
        # --- 防止重复注册 -------------------------------------------------
        if name in cls._registry:
            logger.debug("[Calibrator] '%s' already registered – skip duplicate call", name)
            return
        if not os.path.isfile(pkl_path):
            logger.warning("[Calibrator] pkl '%s' not found – '%s' downgraded to identity", pkl_path, name)
            cls._registry[name] = lambda p, _: p
            return
        with open(pkl_path, "rb") as fh:
            model = pickle.load(fh)

        # --- IsotonicRegression 或任意带 predict 的对象 ---
        # 统一用 predict；支持标量/数组；概率型默认裁剪到 [0,1]（可被 ctx['clip']=False 关闭）
        if (_SkIso is not None and isinstance(model, _SkIso)) or hasattr(model, "predict"):
            def _predict_any(x, ctx):
                arr = np.asarray(x, dtype=float)
                y = np.asarray(model.predict(arr.ravel()), dtype=float)
                # 还原形状
                y = y.reshape(arr.shape)
                do_clip = bool(ctx.get("clip", CalibratorRegistry._is_prob_name(name)))
                if do_clip:
                    y = np.clip(y, 0.0, 1.0)
                # 与输入类型保持一致
                if np.ndim(x) == 0:
                    return float(y.reshape(-1)[0])
                return y
            cls._registry[name] = lambda p, ctx: _predict_any(p, ctx)

        # --- Beta-Binomial (示例：存成 dict{'a':…, 'b':…}) ---
        elif isinstance(model, dict) and {"a", "b"} <= model.keys():
            # ✅ 替换为 Beta 先验 + 软计数平滑（posterior mean）
            # p_cal = (a + k_hit + m*p_raw) / (a+b + k_hit + k_miss + m)
            a0 = float(model.get("a", 1.0))
            b0 = float(model.get("b", 1.0))
            m0 = float(model.get("m_soft", 0.0))  # 软证据强度，可在 ctx 覆盖
            def _beta_soft(p_raw, ctx: Dict[str, Any]):
                arr = np.asarray(p_raw, dtype=float)
                k_hit  = float(ctx.get("k_hit", 0.0))
                k_miss = float(ctx.get("k_miss", 0.0))
                m = float(ctx.get("m_soft", m0))
                p = np.clip(arr, 0.0, 1.0)
                a_post = a0 + k_hit + m * p
                b_post = b0 + k_miss + m * (1.0 - p)
                denom = a_post + b_post
                out = np.where(denom > 0, a_post / denom, p)
                if np.ndim(p_raw) == 0:
                    return float(out.reshape(-1)[0])
                return out
            cls._registry[name] = _beta_soft
        # --- Piecewise Linear EQM for regression/value calibration ---
        elif isinstance(model, dict) and {"x_knots", "y_knots"} <= model.keys():
            xk = np.asarray(model["x_knots"], dtype=float).ravel()
            yk = np.asarray(model["y_knots"], dtype=float).ravel()
            if xk.ndim != 1 or yk.ndim != 1 or xk.size != yk.size or xk.size < 2:
                logger.warning("[Calibrator] bad knots – '%s' downgraded to identity", name)
                cls._registry[name] = lambda p, _: p
            else:
                # ---- 预处理：按 x 升序、去重、防 0 间距、保证单调 ----
                order = np.argsort(xk)
                xk, yk = xk[order], yk[order]
                # 去除重复或过近的 x（避免除以 0）；保留首个
                keep = np.ones_like(xk, dtype=bool)
                eps = 1e-12
                keep[1:] = np.diff(xk) > eps
                xk, yk = xk[keep], yk[keep]
                if xk.size < 2:
                    logger.warning("[Calibrator] insufficient unique knots – '%s' downgraded to identity", name)
                    cls._registry[name] = lambda p, _: p
                    return
                # 若 y 非单调，做一次上凸包式单调化（保序）
                if np.any(np.diff(yk) < -eps):
                    yk = np.maximum.accumulate(yk)
                # 预计算尾段斜率
                dx_lo = max(float(xk[1] - xk[0]), 1e-12)
                dx_hi = max(float(xk[-1] - xk[-2]), 1e-12)
                s_lo = (yk[1] - yk[0]) / dx_lo
                s_hi = (yk[-1] - yk[-2]) / dx_hi


                # 默认参数，可被 ctx 覆盖
                base_gamma_hi = float(model.get("gamma_hi", 1.0))
                base_gamma_lo = float(model.get("gamma_lo", 1.0))
                base_slope_min = float(model.get("slope_min", 1.0))
                h_focus = int(model.get("h_focus", 8))  # 近端 horizon 加强（默认前 8 分钟）
                clip_min = float(model.get("clip_min", yk[0]))
                clip_max = float(model.get("clip_max", yk[-1]))

                def _interp_extrap(v: float) -> float:
                    """严格线性插值 + 线性外推（不使用 np.interp 的常值外推）"""
                    # 二分定位段
                    i = int(np.searchsorted(xk, v) - 1)
                    if i < 0:
                        # 左侧外推
                        m = (yk[1] - yk[0]) / (xk[1] - xk[0])
                        return float(yk[0] + m * (v - xk[0]))
                    elif i >= xk.size - 1:
                        # 右侧外推
                        m = (yk[-1] - yk[-2]) / (xk[-1] - xk[-2])
                        return float(yk[-1] + m * (v - xk[-1]))
                    else:
                        # 区间内插
                        m = (yk[i+1] - yk[i]) / (xk[i+1] - xk[i])
                        return float(yk[i] + m * (v - xk[i]))

                def _fn(p_raw, ctx: Dict[str, Any]):
                    arr = np.asarray(p_raw, dtype=float)
                    slope_min = float(ctx.get("slope_min", base_slope_min))
                    gamma_hi = float(ctx.get("gamma_hi", base_gamma_hi))
                    gamma_lo = float(ctx.get("gamma_lo", base_gamma_lo))
                    h = int(ctx.get("h", 0) or 0)
                    if h > 0 and h <= h_focus:
                        gamma_hi = max(gamma_hi, 1.05)
                        gamma_lo = max(gamma_lo, 1.05)
                    # 标量路径
                    if arr.ndim == 0:
                        v = float(arr)
                        if not math.isfinite(v):
                            return v
                        base = _interp_extrap(v)
                        out = base
                        if v <= xk[1] and s_lo < slope_min and gamma_lo > 1.0:
                            out = yk[1] + (base - yk[1]) * gamma_lo
                        if v >= xk[-2] and s_hi < slope_min and gamma_hi > 1.0:
                            out = yk[-2] + (out - yk[-2]) * gamma_hi
                        if ctx.get("clip", False):
                            out = float(np.clip(out, clip_min, clip_max))
                        return float(out)
                    # 向量路径（逐点外推 + 尾部温度）
                    base = np.array([_interp_extrap(v) if np.isfinite(v) else v for v in arr.ravel()], dtype=float).reshape(arr.shape)
                    out = base.copy()
                    lo_mask = (arr <= xk[1]) & np.isfinite(arr) & (s_lo < slope_min) & (gamma_lo > 1.0)
                    hi_mask = (arr >= xk[-2]) & np.isfinite(arr) & (s_hi < slope_min) & (gamma_hi > 1.0)
                    out[lo_mask] = yk[1] + (base[lo_mask] - yk[1]) * gamma_lo
                    out[hi_mask] = yk[-2] + (out[hi_mask] - yk[-2]) * gamma_hi
                    if ctx.get("clip", False):
                        out = np.clip(out, clip_min, clip_max)
                    return out

                cls._registry[name] = _fn
        else:                 # 回退恒等映射，避免运行期崩溃
            logger.warning("[Calibrator] unknown object – '%s' downgraded to identity", name)
            cls._registry[name] = lambda p, _: p
        logger.info("[Calibrator] '%s' loaded from %s", name, pkl_path)

    @classmethod
    def apply(cls, name: str, *, p_raw: float, **ctx) -> float:
        """安全调用：若未注册则原样返回 p_raw。支持标量/数组输入，返回同形状。"""
        fn = cls._registry.get(name)
        if fn is None:
            return p_raw
        try:
            out = fn(p_raw, ctx)
            # 与输入类型保持一致
            if np.ndim(p_raw) == 0:
                try:
                    return float(out)
                except Exception:
                    return p_raw
            return out
        except Exception as e:
            logger.warning("[Calibrator] '%s' failed: %s – fallback identity", name, e)
            return p_raw
