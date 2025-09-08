import logging
from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame
import pandas as pd
from typing import Optional, List, Dict, Union
class ModelTrainer:
    def __init__(self,
                 target_column: str,
                 prediction_length: int,
                 eval_metric: str = "MAE",
                 path_to_save_predictor: str = "autogluon_predictor",
                 known_covariates_names: list[str] | None = None,
                 random_seed: int | None = None,            # NEW
                 enable_ensemble: bool = True):
        """
        初始化模型训练器。

        Args:
            target_column (str): 要预测的目标列的名称。
            prediction_length (int): 需要预测的未来时间步数量。
            eval_metric (str, optional): 用于模型选择和评估的指标。默认为 "MAE"。
            path_to_save_predictor (str, optional): 训练好的预测器保存的路径。
                                                 AutoGluon 会自动在此路径下创建子目录。
                                                 默认为 "autogluon_predictor"。
            known_covariates_names (list[str] | None, optional): 已知协变量的列名列表。
                                                              默认为 None
            random_seed (int | None, optional): 训练与数据切分的随机种子，确保可复现。默认为 None。
            enable_ensemble (bool, optional): 是否在 fit 结束做加权集成。A/B 实验建议设 False。默认为 True。
        """
        self.target_column = target_column
        self.prediction_length = prediction_length
        self.eval_metric = eval_metric
        self.path_to_save_predictor = path_to_save_predictor
        self.known_covariates_names = known_covariates_names
        self.random_seed = random_seed
        self.enable_ensemble = enable_ensemble
        self.logger = logging.getLogger(self.__class__.__name__)
        if not self.logger.handlers:  # 检查是否已经有处理器
            handler = logging.StreamHandler() # 输出到控制台
            # 您可以为这个logger设置特定的格式和级别，如果需要的话
            # formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            # handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO) # 设置希望看到的日志级别，例如INFO或DEBUG
        
        self.predictor = None
        self.logger.info(f"ModelTrainer initialized for target '{self.target_column}'. Predictor will be saved to '{self.path_to_save_predictor}'.")

    def train(self,
            train_data: TimeSeriesDataFrame,
            tuning_data: TimeSeriesDataFrame | None = None,
            presets: str = "medium_quality",
            time_limit: int | None = None,
            hyperparameters: dict | None = None,
            hyperparameter_tune_kwargs: dict | str | None = None,
            # --- 新增参数 ---
            num_val_windows: int = 1,
            refit_full: bool = False,
            refit_every_n_windows: int | None = None,   # ← NEW
            quantile_levels: list[float] | None = None
            ) -> TimeSeriesPredictor:
        """
        使用给定的训练数据和可选的验证数据来训练时间序列模型。

        Args:
            train_data (TimeSeriesDataFrame): 训练数据，应包含目标列和所有协变量。
            tuning_data (TimeSeriesDataFrame | None, optional): 验证数据（调优数据）。
                                                            如果为 None，AutoGluon 会从 train_data 中自动划分。
                                                            默认为 None。
            presets (str, optional): AutoGluon 的预设配置，影响训练速度和模型质量。
                                     可选值如: "fast_training", "medium_quality", "high_quality", "best_quality"。
                                     默认为 "medium_quality"。
            time_limit (int | None, optional): 训练过程的总时间限制（秒）。默认为 None (无限制)。
            hyperparameters (dict | None, optional): 指定要训练的特定模型及其超参数。默认为 None。
            hyperparameter_tune_kwargs (dict | str | None, optional): 超参数调整的相关设置。
                                                                   默认为 None。
            **kwargs: 其他传递给 predictor.fit() 的参数。

        Returns:
            TimeSeriesPredictor: 训练好的 AutoGluon TimeSeriesPredictor 对象。
        """
        
        self.logger.info(f"Starting model training for target '{self.target_column}'...")
        self.logger.info(f"Prediction length: {self.prediction_length}, Eval metric: {self.eval_metric}")
        self.logger.info(f"Train data shape: {train_data.shape}")
        if tuning_data is not None:
            self.logger.info(f"Tuning data shape: {tuning_data.shape}")
        if self.known_covariates_names:
            self.logger.info(f"Known covariates: {self.known_covariates_names}")
        else:
            self.logger.info("No known covariates specified.")
        if quantile_levels:
            self.logger.info(f"Quantile levels: {quantile_levels}")
        else:
            self.logger.info("Quantile levels: Using AutoGluon defaults.")
        self.logger.info(f"Random seed: {self.random_seed} | Enable ensemble: {self.enable_ensemble}")
        self.predictor = TimeSeriesPredictor(
            target=self.target_column,
            prediction_length=self.prediction_length,
            path=self.path_to_save_predictor, # 模型会自动保存在此路径
            eval_metric=self.eval_metric,
            known_covariates_names=self.known_covariates_names,
            quantile_levels=quantile_levels,  # 将 quantile_levels 传递给构造函数
        )
        self.logger.info(f"Fitting predictor with presets='{presets}', time_limit={time_limit}s.")
        if hyperparameters:
            self.logger.info(f"Custom hyperparameters provided.") # 日志可以更详细地打印超参数键
        if hyperparameter_tune_kwargs:
            self.logger.info(f"Hyperparameter tuning enabled with kwargs: {hyperparameter_tune_kwargs}")
        
        self.logger.info(f"Calling predictor.fit with following crucial arguments:")
        self.logger.info(f"  tuning_data is None: {tuning_data is None}")
        if tuning_data is not None:
            self.logger.info(f"  tuning_data shape: {tuning_data.shape}")
        self.logger.info(f"  num_val_windows: {num_val_windows}")
        self.logger.info(f"  refit_full: {refit_full}")


        self.predictor.fit(
            train_data,
            tuning_data=tuning_data,
            presets=presets,
            time_limit=time_limit,
            hyperparameters=hyperparameters,
            hyperparameter_tune_kwargs=hyperparameter_tune_kwargs,
            num_val_windows=num_val_windows,
            refit_full=refit_full,
            refit_every_n_windows=refit_every_n_windows,   # ← NEW
            enable_ensemble=self.enable_ensemble,     
            random_seed=self.random_seed,
        )

        self.logger.info(f"Model training completed for target '{self.target_column}'.")
        self.logger.info(f"Predictor saved at: {self.predictor.path}")
        
        # 显示排行榜信息
        if hasattr(self.predictor, 'leaderboard'):
             # leaderboard 方法需要数据来评估，通常用 tuning_data 或 train_data (如果 tuning_data is None)
            board_data = tuning_data if tuning_data is not None else train_data
            try:
                # 确保 board_data 包含所有必要的协变量列（如果模型使用了）
                # AutoGluon 的 leaderboard 通常在 fit 之后可以直接调用，它会使用内部的验证分数
                # 如果想在特定数据集上评估，需要传入数据
                lb = self.predictor.leaderboard(board_data, silent=True) # 使用 silent=True 避免过多打印
                self.logger.info(f"\n--- Leaderboard (scores on validation data used during fit) for '{self.target_column}' ---")
                with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 1000):
                    self.logger.info(f"\n{lb}")
            except Exception as e:
                self.logger.warning(f"Could not generate leaderboard automatically after fit: {e}")
                self.logger.info("You can generate it later using ModelEvaluator or predictor.leaderboard(data).")


        return self.predictor

    def get_predictor(self) -> TimeSeriesPredictor | None:
        """返回已训练的预测器对象。"""
        if self.predictor is None:
            self.logger.warning("Predictor has not been trained yet. Call train() first or load a predictor.")
        return self.predictor