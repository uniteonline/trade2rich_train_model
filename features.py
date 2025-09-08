# *** a/pipeline/features.py
# --- b/pipeline/features.py
# @@
import pandas as pd
import numpy as np

def add_dyn_features(tsdf: pd.DataFrame, value_col: str = "target") -> pd.DataFrame:
    """
    为每条序列新增：
      - 1m logret、abs logret
      - 8m 实现波动（平方根化的方差）与 8m 价差区间(range)
      - 分钟/小时/星期等日历特征
    结果放到列：feat_logret1, feat_absret1, feat_rvol8, feat_range8, feat_minute, feat_hour, feat_dow
    """
    df = tsdf.sort_index()
    g = df.groupby(level=0, group_keys=False)
    def _per_item(x):
        v = x[value_col].astype(float)
        r = np.log(v).diff()
        x["feat_logret1"]  = r
        x["feat_absret1"]  = r.abs()
        x["feat_rvol8"]    = r.rolling(8, min_periods=3).std().pipe(lambda s: np.sqrt(8) * s)
        x["feat_range8"]   = v.rolling(8, min_periods=3).apply(lambda a: np.max(a)-np.min(a), raw=True)
        idx = x.index.get_level_values(1)
        x["feat_minute"]   = idx.minute.astype(int)
        x["feat_hour"]     = idx.hour.astype(int)
        x["feat_dow"]      = idx.dayofweek.astype(int)
        return x
    df = g.apply(_per_item)
    return df

def oversample_high_vol_windows(df: pd.DataFrame, value_col: str = "target", pred_len: int = 64) -> pd.DataFrame:
    """
    以“未来 8m 区间”作为权重，对高波动起点做 1~2 倍复制，轻量过采样。
    仅复制起点行，并带上一个 'copy_weight' 供下游 DataLoader/AG 使用（若不支持权重，则直接 concat 复制窗）。
    """
    g = df.groupby(level=0)
    starts = []
    for k, x in g:
        x = x.sort_index()
        v = x[value_col].astype(float).to_numpy()
        # 未来 8m 区间（向前看，训练构造窗口时会使用）
        rng8 = np.array([np.max(v[i+1:i+9])-np.min(v[i+1:i+9]) if i+9<=len(v) else np.nan
                         for i in range(len(v))])
        thr = np.nanpercentile(rng8, 75)
        mark = (rng8 >= thr)
        sidx = x.index[mark]
        if len(sidx):
            dup = x.loc[(slice(None), sidx.get_level_values(1)), :].copy()
            dup["copy_weight"] = 2.0
            starts.append(dup.iloc[::pred_len, :])  # 以预测窗口步长抽样起点
    if not starts:
        return df
    overs = pd.concat(starts, axis=0).drop(columns=df.columns.difference(["copy_weight"]), errors="ignore")
    # 简化：直接拼接（多数 AG 版本不支持 per-row weight），等效于过采样
    return pd.concat([df, overs.reindex(df.columns, axis=1, fill_value=np.nan)], axis=0).sort_index()
