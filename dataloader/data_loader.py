import pandas as pd
import numpy as np # 仍然可能在 WarmupNaTRimmer 或 NaN 填充中用到
import logging
import os
# import json # 如果 FeatureScaler 的实现细节不再此类中，可能不需要
import hashlib

from .utils import WarmupNaTRimmer


class CryptoDataLoader:
    def __init__(self,
                 csv_path: str,
                 ts_col_name: str = 'ts',
                 item_id: str = 'btc_min',
                 trimmer_cols_to_check: list[str] | None = None,
                 log_return_cols: list[str] | None = None,      # ➕ 需要转 log-return 的列
                 cache_dir: str | None = "/home/ubuntu/autogluon/dataset/dataloader_cache_unscaled"):
        self.csv_path = csv_path
        self.ts_col_name_in_csv = ts_col_name
        self.item_id_val = item_id
        self.item_id_col_for_ag = "item_id" # AutoGluon 期望的 item_id 列名
        self.trimmer_cols_to_check = trimmer_cols_to_check
        self.log_return_cols = log_return_cols or ["open", "high", "low", "close"]
        self.cache_dir = cache_dir

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)
        # 假设主脚本统一配置日志 handler

        try:
            self._trimmer = WarmupNaTRimmer()
        except NameError as e:
            self.logger.error(f"无法实例化 WarmupNaTRimmer。请确保其已定义或导入。错误: {e}")
            raise
        self.logger.info(f"CryptoDataLoader initialized. Cache for unscaled data: {self.cache_dir if self.cache_dir else 'Disabled'}")

    def _generate_cleaned_df_cache_key(self) -> str:
        """为清洗后但未经缩放的DataFrame的缓存文件名生成一个唯一的字符串键。"""
        trim_cols_str = repr(sorted(self.trimmer_cols_to_check)) if self.trimmer_cols_to_check is not None else "None"
        try:
            csv_mtime = os.path.getmtime(self.csv_path)
        except OSError:
            csv_mtime = "file_not_accessible"
            self.logger.warning(f"无法获取文件 {self.csv_path} 的修改时间，缓存可能不会因文件内容更改而自动失效。")

        key_parts = [
            f"csv_path:{self.csv_path}",
            f"csv_mtime:{csv_mtime}",
            f"trim_cols_check:{trim_cols_str}",
            f"log_return_cols:{','.join(sorted(self.log_return_cols))}",  # ➕ 使缓存对列变动敏感
        ]
        return ";".join(key_parts)

    def _get_cleaned_df_cache_filepath(self) -> str | None:
        """生成清洗后但未经缩放数据的缓存文件的完整路径。"""
        if not self.cache_dir:
            return None
        key_string = self._generate_cleaned_df_cache_key()
        hashed_key = hashlib.md5(key_string.encode('utf-8')).hexdigest()
        cache_filename = f"df_cleaned_for_scaling_cache_{hashed_key}.pkl"
        return os.path.join(self.cache_dir, cache_filename)

    # 新增: 返回值第三项 raw_price_df，用于后续还原价格
    def load_cleaned_pandas_df(
        self
    ) -> tuple[pd.DataFrame | None, str | None, pd.DataFrame | None]:
        """
        从CSV加载数据，应用WarmupNaTRimmer和NaN填充。
        返回一个包含所有列的 Pandas DataFrame 和实际使用的时间戳列名。
        特征缩放将在此方法外部进行。
        """
        self.logger.info("Starting data loading and initial cleaning (to return Pandas DataFrame)...")

        cache_filepath = self._get_cleaned_df_cache_filepath()
        actual_ts_col_name = ""
        df_cleaned_with_itemid: pd.DataFrame | None = None
        raw_price_df:          pd.DataFrame | None = None   # ← NEW

        if cache_filepath and os.path.exists(cache_filepath):
            try:
                self.logger.info(f"Attempting to load cleaned unscaled data from cache: {cache_filepath}")
                # ── ⬇ 从文件中同时恢复两张表 ⬇ ────────────────────────
                df_cleaned_with_itemid, raw_price_df = pd.read_pickle(cache_filepath)
                # ───────────────────────────────────────────────────────
                self.logger.info(
                    f"Successfully loaded cleaned Pandas DataFrame from cache. "
                    f"Shape: {df_cleaned_with_itemid.shape}; "
                    f"raw_price_df shape: {None if raw_price_df is None else raw_price_df.shape}"
                )
                # 从缓存的DataFrame中确定时间戳列名
                if isinstance(self.ts_col_name_in_csv, int):
                    # 假设缓存的DataFrame在保存前，ts列已经是其字面名称
                    # 这个逻辑可能需要调整，取决于缓存时列名的状态
                    # 为了简单，假设ts_col_name_in_csv是字面名或能从列中找到
                    temp_df_cols = df_cleaned_with_itemid.columns.tolist()
                    if self.item_id_col_for_ag in temp_df_cols: temp_df_cols.remove(self.item_id_col_for_ag) # 排除 item_id 再用索引

                    if self.ts_col_name_in_csv < len(temp_df_cols): # 用排除item_id后的列索引
                        actual_ts_col_name = temp_df_cols[self.ts_col_name_in_csv]

                    elif self.ts_col_name_in_csv < len(df_cleaned_with_itemid.columns) and \
                         df_cleaned_with_itemid.columns[self.ts_col_name_in_csv] != self.item_id_col_for_ag : # 确保不是 item_id 列
                         actual_ts_col_name = df_cleaned_with_itemid.columns[self.ts_col_name_in_csv]

                    else: # pragma: no cover
                        raise ValueError("Cached DataFrame structure mismatch for ts_col_name index.")
                elif self.ts_col_name_in_csv in df_cleaned_with_itemid.columns:
                    actual_ts_col_name = self.ts_col_name_in_csv
                else: # pragma: no cover
                     raise ValueError(f"Timestamp column '{self.ts_col_name_in_csv}' not found in cached DataFrame.")
                self.logger.info(f"Timestamp column from cached data identified as '{actual_ts_col_name}'.")

            except Exception as e: # pragma: no cover
                self.logger.warning(f"Failed to load from cache file '{cache_filepath}': {e}. Reprocessing data.", exc_info=True)
                df_cleaned_with_itemid = None
        else:
            if cache_filepath:
                self.logger.info(f"Cache file not found: {cache_filepath}. Processing data from scratch.")
            else:
                self.logger.info("Caching disabled. Processing data from scratch.")
            df_cleaned_with_itemid = None

        if df_cleaned_with_itemid is None:
            try:
                df = pd.read_csv(self.csv_path)
            except FileNotFoundError: # pragma: no cover
                self.logger.error(f"CSV file not found at '{self.csv_path}'")
                raise
            except Exception as e: # pragma: no cover
                self.logger.error(f"Error loading CSV from '{self.csv_path}': {e}")
                raise
            self.logger.info(f"Loaded CSV from '{self.csv_path}'. Shape: {df.shape}. Columns: {df.columns.tolist()}")

            if isinstance(self.ts_col_name_in_csv, int):
                if self.ts_col_name_in_csv < len(df.columns):
                    actual_ts_col_name = df.columns[self.ts_col_name_in_csv]
                else: # pragma: no cover
                    raise ValueError(f"Timestamp column index {self.ts_col_name_in_csv} out of bounds.")
            elif isinstance(self.ts_col_name_in_csv, str) and self.ts_col_name_in_csv in df.columns:
                actual_ts_col_name = self.ts_col_name_in_csv
            else: # pragma: no cover
                raise ValueError(f"Timestamp column '{self.ts_col_name_in_csv}' not found.")
            self.logger.info(f"Timestamp column identified as '{actual_ts_col_name}'.")

            try:
                df[actual_ts_col_name] = pd.to_datetime(df[actual_ts_col_name])
                df = df.sort_values(by=actual_ts_col_name)
                df_indexed = df.set_index(actual_ts_col_name, drop=True)
            except Exception as e: # pragma: no cover
                self.logger.error(f"Error processing timestamp column '{actual_ts_col_name}': {e}")
                raise
            self.logger.info("Timestamp column processed and DataFrame sorted.")

            cols_for_trimming = self.trimmer_cols_to_check if self.trimmer_cols_to_check is not None else df_indexed.columns.tolist()
            df_trimmed = self._trimmer.trim_warmup(df_indexed, columns_to_check=cols_for_trimming)
            if df_trimmed.empty: raise ValueError("DataFrame is empty after WarmupNaTRimmer.")
            df_to_process = df_trimmed.reset_index(drop=False) # actual_ts_col_name 成为列
            self.logger.info(f"Warmup trimming complete. Shape: {df_to_process.shape}")

            df_cleaned_no_itemid = df_to_process.copy()

            # -------- 复制原始价格列，供后续还原 log-ret --------
            # 只保留 timestamp 与 self.log_return_cols，对齐方便
            raw_cols_to_keep = [actual_ts_col_name] + self.log_return_cols
            raw_price_df = df_cleaned_no_itemid[raw_cols_to_keep].copy()
            # ★ 给原价表也加入 item_id，方便后续对齐
            raw_price_df[self.item_id_col_for_ag] = self.item_id_val
            # 1) 先把“全 NaN 列”直接丢掉（这些列必然会被 AutoGluon 忽略）
            all_nan_cols = df_cleaned_no_itemid.columns[df_cleaned_no_itemid.isna().all()].tolist()
            if all_nan_cols:
                self.logger.warning(f"Dropping all-NaN columns before fill: {all_nan_cols}")
                df_cleaned_no_itemid.drop(columns=all_nan_cols, inplace=True)

            # 2) 仅对“至少有一个非 NaN 的列”做 ffill/bfill，避免把‘孤立一个值’扩散成常量列
            has_any = df_cleaned_no_itemid.notna().any(axis=0)
            cols_can_fill = has_any[has_any].index.tolist()
            if cols_can_fill:
                df_cleaned_no_itemid[cols_can_fill] = (
                    df_cleaned_no_itemid[cols_can_fill].ffill().bfill()
                )

            # 3) 强制把所有候选特征列转为纯数值（非数值变 NaN），再次丢弃“转数值后仍全 NaN”的列
            numeric_coerced = df_cleaned_no_itemid.drop(columns=[actual_ts_col_name], errors="ignore").apply(
                pd.to_numeric, errors="coerce"
            )
            # 保留 timestamp 列，再拼回
            df_cleaned_no_itemid = pd.concat(
                [df_cleaned_no_itemid[[actual_ts_col_name]], numeric_coerced], axis=1
            )
            all_nan_after_cast = numeric_coerced.columns[numeric_coerced.isna().all()].tolist()
            if all_nan_after_cast:
                self.logger.warning(f"Dropping columns that became all-NaN after numeric casting: {all_nan_after_cast}")
                df_cleaned_no_itemid.drop(columns=all_nan_after_cast, inplace=True)
            # ---------- 去掉强重复/同义的列（保留首选名） ----------
            def _drop_near_duplicates(df: pd.DataFrame,
                                      pairs: list[tuple[str, str]],
                                      atol: float = 1e-12) -> pd.DataFrame:
                for keep, drop in pairs:
                    if keep in df.columns and drop in df.columns:
                        a = pd.to_numeric(df[keep], errors="coerce")
                        b = pd.to_numeric(df[drop], errors="coerce")
                        # 仅比较两者都非 NaN 的位置
                        m = a.notna() & b.notna()
                        if m.any():
                            max_diff = (a[m] - b[m]).abs().max()
                            if pd.isna(max_diff):
                                continue
                            if float(max_diff) <= atol:
                                self.logger.warning(
                                    f"Dropping near-duplicate column '{drop}' (≈ '{keep}', max|Δ|={float(max_diff):.3g})"
                                )
                                df.drop(columns=[drop], inplace=True)
                return df

            synonym_pairs = [
                ("rv5", "BTC_RV_5m"),
                ("z1", "BTC_Return_Z_1m_30m"),
                ("imb", "Depth_Imbalance_Top"),
                ("dimb", "Depth_Imbalance_Change_1m"),
                ("imb1m", "Taker_Imbalance_1m"),
                ("ret1", "mom_1m"),
                ("v1m", "1m_cvolume"),  # 若两者本质相同；如无 v1m 则不会触发
            ]
            df_cleaned_no_itemid = _drop_near_duplicates(df_cleaned_no_itemid, synonym_pairs, atol=1e-12)

            # ---------- 生成对数收益并删除原价列 ----------
            for col in self.log_return_cols:
                lr_name = f"{col}_log_ret"
                # 使用 NumPy 直接计算 ln(Pt / Pt-1)
                df_cleaned_no_itemid[lr_name] = np.log(
                    df_cleaned_no_itemid[col] / df_cleaned_no_itemid[col].shift(1)
                ).fillna(0.0)  # 首行 NaN → 0
            df_cleaned_no_itemid.drop(columns=self.log_return_cols, inplace=True)
            self.logger.info(
                f"Converted {self.log_return_cols} to log-return "
                f"and dropped raw price columns."
            )
            self.logger.info(f"Log-return conversion complete. Shape: {df_cleaned_no_itemid.shape}")

            # 添加 item_id
            df_cleaned_with_itemid = df_cleaned_no_itemid.copy()
            df_cleaned_with_itemid[self.item_id_col_for_ag] = self.item_id_val
            self.logger.info(f"Added item_id column '{self.item_id_col_for_ag}'.")

            if cache_filepath:
                try:
                    os.makedirs(os.path.dirname(cache_filepath), exist_ok=True)  # 使用 dirname
                    # ── ⬇ 将两张表打包一起缓存 ⬇ ────────────────────────
                    pd.to_pickle((df_cleaned_with_itemid, raw_price_df), cache_filepath)
                    # ────────────────────────────────────────────────────
                    self.logger.info(
                        f"Saved cleaned unscaled Pandas DataFrame (shape {df_cleaned_with_itemid.shape}) "
                        f"and raw_price_df (shape {raw_price_df.shape}) to cache: {cache_filepath}"
                    )
                except Exception as e:  # pragma: no cover
                    self.logger.warning(f"Failed to save to cache '{cache_filepath}': {e}", exc_info=True)

        
        # 确保 actual_ts_col_name 在返回前是正确设置的
        if not actual_ts_col_name or actual_ts_col_name not in df_cleaned_with_itemid.columns:
            # 再次尝试确定，以防缓存路径的逻辑不够完美
            if isinstance(self.ts_col_name_in_csv, int):
                if self.ts_col_name_in_csv < len(df_cleaned_with_itemid.columns) and df_cleaned_with_itemid.columns[self.ts_col_name_in_csv] != self.item_id_col_for_ag :
                     actual_ts_col_name = df_cleaned_with_itemid.columns[self.ts_col_name_in_csv]
                else: # 尝试从非 item_id 列中推断
                    temp_cols = [c for c in df_cleaned_with_itemid.columns if c != self.item_id_col_for_ag]
                    if self.ts_col_name_in_csv < len(temp_cols):
                        actual_ts_col_name = temp_cols[self.ts_col_name_in_csv]
                    else:
                        raise ValueError("Cannot re-determine timestamp column after loading from cache / processing.")
            elif self.ts_col_name_in_csv in df_cleaned_with_itemid.columns:
                 actual_ts_col_name = self.ts_col_name_in_csv
            else:
                raise ValueError(f"Timestamp column '{self.ts_col_name_in_csv}' missing in final cleaned DataFrame.")
            self.logger.info(f"Final check: Timestamp column is '{actual_ts_col_name}'.")


        # 说明：若命中缓存，raw_price_df 也已一并恢复；若仍为 None，主流程可据此决定是否重算
        return df_cleaned_with_itemid, actual_ts_col_name, raw_price_df
    