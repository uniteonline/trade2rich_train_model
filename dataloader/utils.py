import pandas as pd
import numpy as np
import logging
import json
import os
import yaml

class WarmupNaTRimmer:
    """
    工具类：定位并剔除因 EMA、Rolling 等特征计算导致的开头缺失值行。
    """
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        #self.logger.propagate = False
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


        self.processed_df = df[self.all_selected_cols].copy()

        if self.processed_df.empty: # 检查选择列后DataFrame是否为空
            raise ValueError(f"在选择列 {self.all_selected_cols} 后数据为空。原始df行数: {len(df)}")

        if self.processed_df.isnull().values.any():
            self.logger.info("数据中存在NaN（可能来自原始数据，或列选择后部分行为空），使用向前填充和向后填充。")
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



class FeatureScaler:
    """
    A utility class for Z-score standardizing features in a pandas DataFrame.
    It operates in two modes:
    1. Fit mode (is_eval=False): Calculates mean and std for specified features,
       saves these stats to a file, and applies the transformation.
    2. Evaluation mode (is_eval=True): Loads pre-calculated stats from a file
       and applies the transformation to new data.
    """
    def __init__(self, stats_filename="feature_scaler_stats.json", stats_dir=".", epsilon=1e-12): # Added epsilon
        """
        Initializes the FeatureScaler.
        :param stats_filename: JSON filename for saving/loading scaler statistics.
        :param stats_dir: Directory for saving/loading statistics files.
        :param epsilon: Small float to consider a standard deviation effectively zero.
        """
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.hasHandlers():
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        os.makedirs(stats_dir, exist_ok=True)
        self.stats_filepath = os.path.join(stats_dir, stats_filename)
        self._scaler_stats: dict[str, dict] = {}
        self.stats_ready: bool = False       # ←★ 新增：是否已完成 fit 并保存
        self.epsilon = epsilon # Store epsilon
        self.logger.info(f"FeatureScaler已初始化。统计数据文件路径: {self.stats_filepath}, Epsilon for std_dev: {self.epsilon}")

    def _save_stats(self):
        """Saves the calculated statistics to a JSON file."""
        try:
            # Convert numpy types to native Python types for JSON serialization if any
            stats_to_save = {}
            for col, stat_values in self._scaler_stats.items():
                stats_to_save[col] = {
                    'mean': float(stat_values['mean']) if stat_values['mean'] is not None else None,
                    'std': float(stat_values['std']) if stat_values['std'] is not None else None
                }

            with open(self.stats_filepath, 'w') as f:
                json.dump(stats_to_save, f, indent=4)
            self.logger.info(f"为 {len(self._scaler_stats)} 个特征的Scaler统计数据已保存至: {self.stats_filepath}")
        except IOError as e:
            self.logger.error(f"保存Scaler统计数据失败 {self.stats_filepath}: {e}")
            raise
        except TypeError as e: # Handle potential type issues during conversion for JSON
            self.logger.error(f"保存Scaler统计数据时发生类型错误 (可能存在无法序列化的Numpy类型): {e}")
            self.logger.error(f"Problematic stats: {self._scaler_stats}") # Log problematic stats
            raise


    def _load_stats(self):
        """Loads statistics from a JSON file."""
        if not os.path.exists(self.stats_filepath):
            self.logger.error(f"Scaler统计数据文件未找到: {self.stats_filepath}")
            raise FileNotFoundError(f"Scaler统计数据文件 {self.stats_filepath} 未找到。 "
                                    "请先在训练模式 (is_eval=False) 下运行以拟合和保存统计数据。")
        try:
            with open(self.stats_filepath, 'r') as f:
                self._scaler_stats = json.load(f) # Loaded values will be float or None
            num_loaded_stats = len(self._scaler_stats)
            self.logger.info(f"从 {self.stats_filepath} 加载了 {num_loaded_stats} 个特征的Scaler统计数据。")
            if 0 < num_loaded_stats < 5:
                self.logger.debug(f"加载的统计数据内容 (示例): {self._scaler_stats}")
            elif num_loaded_stats >= 5:
                self.logger.debug(f"加载的统计数据键 (示例): {list(self._scaler_stats.keys())[:5]}")
        except (IOError, json.JSONDecodeError) as e:
            self.logger.error(f"从 {self.stats_filepath} 加载或解析Scaler统计数据失败: {e}")
            raise

    def process(self, df: pd.DataFrame, feature_cols: list,
                exclude_cols: list = None, is_eval: bool = False) -> pd.DataFrame:
        self.logger.info(f"开始处理DataFrame。模式: {'评估 (EVALUATION)' if is_eval else '拟合 (FIT)'}。 "
                         f"初始 feature_cols 数量: {len(feature_cols)}。")
        if exclude_cols:
            self.logger.info(f"Exclude_cols 数量: {len(exclude_cols)}。排除的列: {exclude_cols if len(exclude_cols) < 10 else str(exclude_cols[:10])+'...'}")
        else:
            exclude_cols = []

        if not isinstance(df, pd.DataFrame):
            self.logger.error("输入 'df' 不是一个pandas DataFrame。")
            raise TypeError("输入 'df' 必须是一个pandas DataFrame。")
        # Input type checks for feature_cols and exclude_cols are fine.

        if df.empty:
            self.logger.warning("输入DataFrame为空，直接返回。")
            return df

        df_processed = df.copy()
        original_shape = df_processed.shape
        self.logger.info(f"输入DataFrame的形状: {original_shape}")

        cols_to_scale_in_df_candidates = [col for col in feature_cols if col in df_processed.columns]
        # Log columns in feature_cols but not in df_processed.columns if needed
        missing_cols = [col for col in feature_cols if col not in df_processed.columns]
        if missing_cols:
            self.logger.warning(f"这些候选特征列在DataFrame中未找到，将被跳过: {missing_cols}")

        cols_to_scale = [col for col in cols_to_scale_in_df_candidates if col not in exclude_cols]
        self.logger.info(f"实际将被缩放的列 (存在于DataFrame且未被排除): {cols_to_scale if len(cols_to_scale) < 20 else str(cols_to_scale[:20]) + '... (共 ' + str(len(cols_to_scale)) + ' 列)'}。数量: {len(cols_to_scale)}")


        if not cols_to_scale:
            self.logger.info("没有特征需要缩放。返回原始DataFrame的副本。")
            return df_processed

        if not is_eval: # Fit mode
            self.logger.info("拟合模式：正在计算、保存统计数据，然后进行转换。")
            current_calculated_stats = {}
            for col in cols_to_scale:
                self.logger.debug(f"正在为列 '{col}' 计算统计数据...")
                series_for_stats = df[col].copy() # Use original df for stats calculation

                if not pd.api.types.is_numeric_dtype(series_for_stats):
                    original_dtype = series_for_stats.dtype
                    series_for_stats = pd.to_numeric(series_for_stats, errors='coerce')
                    self.logger.info(f"为计算统计量，列 '{col}' (原类型: {original_dtype}) 已转换为数值类型。非数值已转为NaN。")
                    if series_for_stats.isnull().all() and not df[col].isnull().all():
                        self.logger.warning(f"列 '{col}' 在转换为数值类型后所有值都变为NaN。请检查数据。")
                
                mean_val = series_for_stats.mean()
                std_val = series_for_stats.std(ddof=0) # Use ddof=0 for population std, more stable if sample size is 1. Pandas default is ddof=1. Sklearn uses ddof=0 (population variance).

                col_mean_stat, col_std_stat = None, None

                if pd.isna(mean_val): # Column is all NaNs or became all NaNs after coerce
                    self.logger.warning(f"统计数据 for '{col}': 均值为NaN (所有值可能都是NaN)。将存储 mean=None, std=None。")
                    # mean_val and std_val remain None
                else:
                    col_mean_stat = mean_val # Already float if not NaN
                    if pd.isna(std_val): # Mean is valid, but std is NaN (e.g., only one non-NaN data point)
                        self.logger.warning(f"统计数据 for '{col}': 均值={col_mean_stat:.4f}, 标准差为NaN (可能只有一个有效值)。将存储 std=0.0 (视为常数)。")
                        col_std_stat = 0.0 # Treat as constant for scaling
                    elif std_val < self.epsilon: # Std is very small (includes exactly 0)
                        self.logger.info(f"统计数据 for '{col}': 均值={col_mean_stat:.4f}, 标准差({std_val:.2e}) 小于 epsilon ({self.epsilon:.0e}) 或为0。将存储 std=0.0 (视为常数)。")
                        col_std_stat = 0.0 # Treat as constant
                    else:
                        col_std_stat = float(std_val)   
                        self.logger.info(f"统计数据 for '{col}': 均值={col_mean_stat:.4f}, 标准差={col_std_stat:.4f}。")
                
                current_calculated_stats[col] = {'mean': col_mean_stat, 'std': col_std_stat}
            
            self._scaler_stats = current_calculated_stats
            if not self._scaler_stats and cols_to_scale:
                self.logger.warning("没有计算出任何有效的统计数据，但有列计划进行缩放。请检查输入数据和列名。")
            self._save_stats()
            self.stats_ready = True  
        else: # Evaluation mode
            self.logger.info("评估模式：正在加载已有的统计数据用于转换。")
            try:
                self._load_stats()
                if not self._scaler_stats:
                    self.logger.error("加载的统计数据为空。无法在评估模式下进行转换。")
                    raise ValueError("加载的Scaler统计数据为空。")
            except FileNotFoundError:
                self.logger.error("在评估模式下进行缩放失败：统计数据文件缺失。")
                raise 
            except Exception as e: 
                self.logger.error(f"在评估模式下因加载统计数据出错而无法进行缩放: {e}")
                raise

        self.logger.info(f"开始应用缩放转换...")
        scaled_cols_count = 0
        for col in cols_to_scale:
            if col not in self._scaler_stats:
                self.logger.warning(f"转换列 '{col}': 在加载的/计算的统计数据中未找到其信息。此列将不被缩放，并将被填充为NaN。")
                if not pd.api.types.is_numeric_dtype(df_processed[col]):
                    df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
                df_processed[col] = np.nan
                continue
            
            stats = self._scaler_stats[col]
            mean_val = stats.get('mean') # Will be float or None
            std_val = stats.get('std')   # Will be float or None

            self.logger.debug(f"转换列 '{col}' 使用 均值={mean_val}, 标准差={std_val}")

            if not pd.api.types.is_numeric_dtype(df_processed[col]):
                original_dtype_transform = df_processed[col].dtype
                df_processed[col] = pd.to_numeric(df_processed[col], errors='coerce')
                if df_processed[col].isnull().all() and not df.loc[df_processed.index, col].isnull().all(): # Check original df for this column
                    self.logger.warning(f"列 '{col}' (原类型: {original_dtype_transform}) 在转换为数值类型后所有值都变为NaN（在转换阶段）。请检查数据。")

            if mean_val is None: # Implies stats were not computable (e.g., all NaNs)
                self.logger.warning(f"转换列 '{col}': 存储的均值为None。此列的缩放值将为NaN。")
                df_processed[col] = np.nan
            elif std_val is None or std_val < self.epsilon: # Std is None (e.g. single value) or effectively zero
                # This covers std_val stored as 0.0 or a very tiny number from fit, or loaded as None
                self.logger.info(f"转换列 '{col}': 存储的标准差 ({std_val if std_val is not None else 'None'}) 无效或小于 epsilon ({self.epsilon:.0e})。缩放后的值设为0.0。")
                df_processed[col] = 0.0 # Scale constant features to 0
            else: # Standard case: mean_val is float, std_val is float >= epsilon
                df_processed[col] = (df_processed[col] - mean_val) / std_val
            
            scaled_cols_count +=1
        
        self.logger.info(f"对 {scaled_cols_count} 列应用了缩放转换。")
        self.logger.info(f"输出DataFrame的形状: {df_processed.shape}")
        if original_shape != df_processed.shape:
            self.logger.warning(f"注意：输出DataFrame形状 {df_processed.shape} 与输入形状 {original_shape} 不同！")
            
        return df_processed
    # ---- 新增：对外公开只读接口，供 ModelEvaluator 取反缩放参数 ----
    def get_stats(self) -> dict[str, dict]:
        """Return a shallow copy of scaler statistics."""
        return self._scaler_stats.copy()


def load_config(config_path="config/config.yaml"):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"Error: Config file not found at {config_path}")
        return None
    except Exception as e:
        print(f"Error loading config file {config_path}: {e}")
        return None

ITEM_ID_COL = "item_id"
TIMESTAMP_COL = "timestamp"
# ─────────── tz / dtype normalization helper ───────────
# 统一 (item_id, timestamp) MultiIndex 的 timestamp 级：
#   · 去掉任何时区信息 → tz-naive  
#   · 强制成 datetime64[ns]  
# 这样来自不同来源的索引才能顺利做 intersection()
def _normalize_multiindex_ts(mi: pd.MultiIndex) -> pd.MultiIndex:
    ts = pd.to_datetime(mi.get_level_values(TIMESTAMP_COL), errors="coerce")
    try:                                # 若本身已 tz-aware，则去 tz
        ts = ts.tz_localize(None)
    except (TypeError, AttributeError):
        pass
    ts = ts.astype("datetime64[ns]")
    return pd.MultiIndex.from_arrays(
        [mi.get_level_values(ITEM_ID_COL), ts],
        names=[ITEM_ID_COL, TIMESTAMP_COL],
    )