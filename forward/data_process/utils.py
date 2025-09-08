import pandas as pd
import numpy as np
import tensorflow as tf
import logging
import hashlib, pathlib, sys
# WarmupNaTRimmer 类应在此文件顶部定义或从其他模块导入
# from .warmup_trimmer import WarmupNaTRimmer # 如果在不同文件

class WarmupNaTRimmer:
    """
    工具类：定位并剔除因 EMA、Rolling 等特征计算导致的开头缺失值行。
    """
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

    def _get_first_valid_positions(self, df: pd.DataFrame, columns_to_check: list[str]) -> dict:
        """获取每列第一个非空值的行整数位置"""
        first_valid_positions = {}
        for col in columns_to_check:
            if col not in df.columns:
                self.logger.warning(f"列 '{col}' 在 DataFrame 中未找到，跳过。")
                continue
            first_valid_idx_label = df[col].first_valid_index()
            if first_valid_idx_label is not None:
                try:
                    # Ensure index is unique before using get_loc if necessary
                    if not df.index.is_unique:
                         self.logger.warning(f"DataFrame index is not unique. get_loc might behave unexpectedly. Processing column '{col}'.")
                         # Handle non-unique index, e.g., reset index or use find
                         # For simplicity, we proceed, but be aware of potential issues.
                    first_valid_positions[col] = df.index.get_loc(first_valid_idx_label)
                except KeyError:
                     # This might happen if first_valid_index returns a label not actually in the index (rare)
                     # Or if the index is non-unique and get_loc fails.
                    self.logger.warning(f"无法定位索引 '{first_valid_idx_label}' (来自列 '{col}')。")
                    first_valid_positions[col] = None
                except Exception as e: # Catch other potential errors
                    self.logger.error(f"在列 '{col}' 获取索引位置时发生错误: {e}")
                    first_valid_positions[col] = None
            else:
                first_valid_positions[col] = None
        return first_valid_positions

    def trim_warmup(self, df: pd.DataFrame, columns_to_check: list[str] | None = None) -> pd.DataFrame:
        """
        裁切 DataFrame 开头的缺失行，直到所有指定列都有值。
        """
        if df.empty:
            self.logger.info("输入 DataFrame 为空，无需裁切。")
            return df

        check_cols = columns_to_check if columns_to_check is not None else df.columns.tolist()
        # Filter out columns not actually present in df to avoid errors
        check_cols = [col for col in check_cols if col in df.columns]

        if not check_cols:
            self.logger.info("没有有效列用于检查，返回原始 DataFrame。")
            return df

        first_valid_col_positions = self._get_first_valid_positions(df, check_cols)

        valid_integer_positions = [pos for pos in first_valid_col_positions.values() if pos is not None]

        if not valid_integer_positions:
            relevant_cols_str = ", ".join(check_cols)
            self.logger.warning(f"在指定的列 ({relevant_cols_str}) 中均未找到有效值。")
            return df # Return original df, let subsequent steps handle it

        trim_row_position = max(valid_integer_positions)

        if trim_row_position < 0: # Should not happen with get_loc normally
             self.logger.error(f"计算出的裁切位置无效 ({trim_row_position})。")
             return df # Return original df as a fallback

        if trim_row_position == 0:
            self.logger.info("无需裁切，所有检查列从第一行开始即有数据。")
            return df.copy() # Return a copy to maintain consistency

        if trim_row_position >= len(df):
             self.logger.warning(f"计算出的裁切位置 ({trim_row_position}) 超出或等于DataFrame长度 ({len(df)})。返回空DataFrame。")
             return df.iloc[0:0].copy()


        df_trimmed = df.iloc[trim_row_position:].copy()

        if df_trimmed.empty:
            self.logger.warning(f"裁切后 DataFrame 为空 (裁切位置: {trim_row_position})。")
        else:
            first_ts = df_trimmed.index[0]
            ts_str = first_ts.strftime("%Y-%m-%d %H:%M:%S") if hasattr(first_ts, "strftime") else str(first_ts)
            self.logger.info(f"已裁切预热期 NaN 行。裁切后首行时间戳: {ts_str} (从原第 {trim_row_position} 行索引开始)") # Corrected logging index

        return df_trimmed


class TimeseriesSlidingWindowDataset:
    def __init__(self,
                 file_path: str,
                 date_col: str,
                 target_cols: list[str],
                 feature_cols: list[str] = None,
                 context_len: int = 512,
                 pred_len: int = 64,
                 normalize: bool = True,
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.1,
                 seed: int = 42):

        self.file_path = file_path
        self.date_col = date_col
        self.target_cols = target_cols
        self.feature_cols = feature_cols
        self.context_len = context_len
        self.pred_len = pred_len
        self.normalize = normalize
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
        self.logger.setLevel(logging.INFO)

        self._load_and_preprocess_data()
        self._split_data()

    def _load_and_preprocess_data(self):
        try:
            df = pd.read_csv(self.file_path)
        except FileNotFoundError:
            self.logger.error(f"数据文件未找到: {self.file_path}")
            raise

        if self.date_col not in df.columns:
            raise ValueError(f"日期列 '{self.date_col}' 不在CSV中。可用列: {df.columns.tolist()}")
        try:
            df[self.date_col] = pd.to_datetime(df[self.date_col])
            df = df.sort_values(by=self.date_col).set_index(self.date_col)
        except Exception as e:
             self.logger.error(f"处理日期列 '{self.date_col}' 时出错: {e}")
             raise

        if self.feature_cols is None:
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            self.defined_feature_cols = [col for col in numeric_cols if col not in self.target_cols]
        else:
            self.defined_feature_cols = self.feature_cols

        self.all_selected_cols = self.target_cols + self.defined_feature_cols
        missing_cols = [col for col in self.all_selected_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"以下指定的列在CSV中未找到: {missing_cols}")

        trimmer = WarmupNaTRimmer()
        # Pass only the necessary columns for trimming check if df is large
        # df_for_trimming = df[self.all_selected_cols].copy() # Creates a copy, potentially large
        # df_trimmed = trimmer.trim_warmup(df_for_trimming, columns_to_check=self.all_selected_cols)
        # Optimization: Trim the original df based on checks on selected columns
        df_trimmed = trimmer.trim_warmup(df, columns_to_check=self.all_selected_cols)


        if df_trimmed.empty:
            raise ValueError("数据在裁剪预热期NaN值后为空。")

        # Select columns *after* trimming rows
        self.processed_df = df_trimmed[self.all_selected_cols].copy()


        if self.processed_df.isnull().values.any():
            self.logger.info("裁剪后数据中仍存在NaN，使用向前填充和向后填充。")
            self.processed_df.fillna(method='ffill', inplace=True)
            self.processed_df.fillna(method='bfill', inplace=True)
            if self.processed_df.isnull().values.any():
                self.logger.warning("填充后仍有NaN，将用0填充剩余NaN。")
                self.processed_df.fillna(0, inplace=True)

        if self.normalize:
            self.scaler_mean = self.processed_df.mean()
            self.scaler_std = self.processed_df.std()
            self.scaler_std[self.scaler_std < 1e-7] = 1.0
            self.processed_df = (self.processed_df - self.scaler_mean) / self.scaler_std
        else:
            self.scaler_mean = None
            self.scaler_std = None

        self.logger.info(f"数据加载和预处理完成。处理后数据形状: {self.processed_df.shape}")

    def _split_data(self):
        n = len(self.processed_df)
        if n < self.context_len + self.pred_len:
             raise ValueError(f"数据点不足 ({n}) 以创建至少一个窗口 (需要 {self.context_len + self.pred_len})。")

        train_end_idx = int(self.train_ratio * n)
        val_end_idx = int((self.train_ratio + self.val_ratio) * n)

        self.train_df = self.processed_df.iloc[:train_end_idx]
        self.val_df = self.processed_df.iloc[train_end_idx:val_end_idx]
        self.test_df = self.processed_df.iloc[val_end_idx:]

        self.logger.info(f"数据分割: 训练集 {len(self.train_df)}, 验证集 {len(self.val_df)}, 测试集 {len(self.test_df)}")
        if len(self.val_df) < self.context_len + self.pred_len:
             self.logger.warning(f"验证集数据点 ({len(self.val_df)}) 不足以创建至少一个完整窗口 (需要 {self.context_len + self.pred_len})。验证集将为空。")
        if len(self.test_df) < self.context_len + self.pred_len:
             self.logger.warning(f"测试集数据点 ({len(self.test_df)}) 不足以创建至少一个完整窗口 (需要 {self.context_len + self.pred_len})。测试集将为空。")


    def _generate_windows_for_df(self, df_subset: pd.DataFrame, shift: int):
        # Check if enough data points exist in the subset
        required_len = self.context_len + self.pred_len
        if len(df_subset) < required_len:
            # Return empty arrays with correct feature dimension
            return np.empty((0, self.context_len, len(self.all_selected_cols)), dtype=np.float32), \
                   np.empty((0, self.pred_len, len(self.all_selected_cols)), dtype=np.float32)

        past_windows, future_windows = [], []
        # Calculate the last possible starting index
        last_start_index = len(df_subset) - required_len
        for i in range(0, last_start_index + 1, shift):
            past_window = df_subset.iloc[i : i + self.context_len].values
            future_window = df_subset.iloc[i + self.context_len : i + self.context_len + self.pred_len].values
            past_windows.append(past_window)
            future_windows.append(future_window)

        if not past_windows:
             # This case should ideally be caught by the length check above, but as a safeguard:
             return np.empty((0, self.context_len, len(self.all_selected_cols)), dtype=np.float32), \
                   np.empty((0, self.pred_len, len(self.all_selected_cols)), dtype=np.float32)

        return np.array(past_windows, dtype=np.float32), np.array(future_windows, dtype=np.float32)

    def get_dataset(self, mode: str = "train", batch_size: int = 32, shuffle: bool = True):
        if mode == "train":
            data_df, shift, do_shuffle = self.train_df, 1, shuffle
        elif mode == "val":
            # --- 修改点：验证集也使用 shift=1 ---
            data_df, shift, do_shuffle = self.val_df, 1, False
        elif mode == "test":
            # 测试集通常保持 shift=pred_len 以进行非重叠评估
            data_df, shift, do_shuffle = self.test_df, self.pred_len, False
        else:
            raise ValueError("mode 必须是 'train', 'val', 或 'test'")

        # Define the expected output signature for the dataset generator
        output_signature = (
            tf.TensorSpec(shape=(None, self.context_len, len(self.all_selected_cols)), dtype=tf.float32), # past_data
            tf.TensorSpec(shape=(None, self.context_len, len(self.all_selected_cols)), dtype=tf.float32), # past_masks
            tf.TensorSpec(shape=(None, self.pred_len, 1), dtype=tf.float32),                              # dummy_future_time_feat
            tf.TensorSpec(shape=(None, self.pred_len, len(self.all_selected_cols)), dtype=tf.float32),  # future_data
            tf.TensorSpec(shape=(None, self.pred_len, len(self.all_selected_cols)), dtype=tf.float32)   # future_masks
        )

        if data_df.empty or len(data_df) < self.context_len + self.pred_len :
            self.logger.warning(f"模式 '{mode}' 的DataFrame为空或数据不足，返回结构化的空数据集。")
            # Create an empty dataset with the correct structure
            def empty_generator():
                 yield from () # Yield nothing
            return tf.data.Dataset.from_generator(empty_generator, output_signature=output_signature).batch(batch_size)


        past_data, future_data = self._generate_windows_for_df(data_df, shift)

        if past_data.shape[0] == 0:
            self.logger.warning(f"未能为模式 '{mode}' 生成任何数据窗口（可能由于数据长度不足）。返回结构化的空数据集。")
            def empty_generator():
                 yield from () # Yield nothing
            return tf.data.Dataset.from_generator(empty_generator, output_signature=output_signature).batch(batch_size)


        past_masks = np.ones_like(past_data, dtype=np.float32)
        future_masks = np.ones_like(future_data, dtype=np.float32)
        dummy_future_time_feat = np.zeros((past_data.shape[0], self.pred_len, 1), dtype=np.float32)

        dataset = tf.data.Dataset.from_tensor_slices(
            (past_data, past_masks, dummy_future_time_feat, future_data, future_masks)
        )

        if do_shuffle:
            # Use reshuffle_each_iteration for better randomness across epochs
            dataset = dataset.shuffle(buffer_size=len(past_data), seed=self.seed, reshuffle_each_iteration=True)

        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        # Get the actual number of samples after window generation
        num_samples_generated = past_data.shape[0]
        self.logger.info(f"为模式 '{mode}' 创建了 tf.data.Dataset。生成样本数: {num_samples_generated}, 批大小: {batch_size}")
        return dataset

    def denormalize(self, data_array: np.ndarray, cols_to_denormalize_names: list[str] = None):
        if not self.normalize or self.scaler_mean is None:
            # self.logger.warning("数据未进行归一化或scaler未初始化，返回原始数据。")
            return data_array

        if cols_to_denormalize_names:
            try:
                # Ensure scaler_mean and scaler_std are pandas Series/DataFrame to use .loc/.iloc
                if not isinstance(self.scaler_mean, (pd.Series, pd.DataFrame)):
                     # If they are numpy arrays, need index mapping differently
                     raise TypeError("scaler_mean is not a pandas Series/DataFrame, cannot use .loc/.iloc.")

                # Get indices based on names from the scaler's index
                mean_subset = self.scaler_mean.loc[cols_to_denormalize_names].values
                std_subset = self.scaler_std.loc[cols_to_denormalize_names].values

                # Check dimension consistency
                if data_array.shape[-1] != len(cols_to_denormalize_names):
                    raise ValueError(f"data_array最后一维 ({data_array.shape[-1]}) 与 "
                                     f"请求反归一化的列数 ({len(cols_to_denormalize_names)}) 不匹配。")

                # Apply denormalization using broadcasting
                return data_array * std_subset + mean_subset
            except (ValueError, KeyError, TypeError) as e:
                self.logger.error(f"反归一化特定列时出错: {e}")
                raise
        else: # Denormalize all columns
             # Ensure scaler_std/mean are numpy arrays for direct broadcasting
             mean_values = self.scaler_mean.values if isinstance(self.scaler_mean, (pd.Series, pd.DataFrame)) else self.scaler_mean
             std_values = self.scaler_std.values if isinstance(self.scaler_std, (pd.Series, pd.DataFrame)) else self.scaler_std

             if data_array.shape[-1] != len(self.all_selected_cols):
                 raise ValueError(f"data_array最后一维 ({data_array.shape[-1]}) 与 "
                                 f"总列数 ({len(self.all_selected_cols)}) 不匹配。")
             return data_array * std_values + mean_values



def verify_scaler(stats_path: str,
                  expected_sha: str | None = None,
                  sha_file: str | None = None) -> None:
    """
    启动推理服务前校验 Scaler 统计量文件是否与训练阶段一致。
    - stats_path   : 统计量 JSON/Pickle 的完整路径
    - expected_sha : 训练阶段记录的 SHA-256（可从 CI/CD 注入）
    - sha_file     : 若 expected_sha 为空，则从该文件读取（默认为
                     同目录下 'scaler_sha256.txt'）
    """
    p = pathlib.Path(stats_path)
    if not p.exists():
        raise FileNotFoundError(f"Scaler stats file not found: {stats_path}")

    if expected_sha is None:
        sha_path = pathlib.Path(sha_file or p.parent / "scaler_sha256.txt")
        expected_sha = sha_path.read_text().strip()

    current = hashlib.sha256(p.read_bytes()).hexdigest()
    if current != expected_sha:
        raise RuntimeError(
            f"❌ Scaler hash mismatch! expected {expected_sha}, got {current}"
        )

    # 日志或打印均可，根据部署框架决定
    print(f"✅ Scaler hash verified ({current})")
