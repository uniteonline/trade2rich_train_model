# utils.py

import logging
import pprint # 用于美观地打印字典
import os
from autogluon.timeseries import TimeSeriesPredictor

class PrintModelState:
    """
    一个工具类，用于加载AutoGluon时序模型并打印其状态和关键参数。
    """
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        # 如果没有配置根logger，这里提供一个基础的流处理器
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.propagate = False # 避免在根logger也配置时重复输出
        self.logger.setLevel(logging.INFO)

    def show_model_details(self, predictor_path: str):
        """
        加载指定路径的TimeSeriesPredictor，并打印其详细信息。

        参数:
            predictor_path (str): TimeSeriesPredictor 保存的目录路径。
        """
        self.logger.info(f"正在尝试从以下路径加载 Predictor: {predictor_path}")
        if not os.path.exists(predictor_path) or not os.path.isdir(predictor_path):
            self.logger.error(f"指定的路径 '{predictor_path}' 不存在或不是一个目录。请检查路径。")
            print(f"错误：Predictor 路径 '{predictor_path}' 无效。")
            return

        try:
            predictor = TimeSeriesPredictor.load(predictor_path)
            self.logger.info("Predictor 加载成功。")
        except Exception as e:
            self.logger.error(f"从路径 '{predictor_path}' 加载 Predictor 失败: {e}", exc_info=True)
            print(f"错误：加载 Predictor 失败，详情请查看日志。")
            return

        print("\n==================================================")
        print(f" Predictor 详细信息: {predictor_path}")
        print("==================================================")

        # 1. 打印 Predictor 的 info() 方法返回的常规信息
        try:
            predictor_info = predictor.info()
            print("\n--- Predictor 常规信息 (predictor.info()) ---")
            if predictor_info:
                pprint.pprint(predictor_info, indent=2, width=100)
            else:
                print("无法获取 Predictor 的常规信息。")
        except Exception as e:
            self.logger.warning(f"获取 Predictor 常规信息时出错: {e}")
            print("获取 Predictor 常规信息时出错。")

        # 2. 获取并打印最佳模型的名称和超参数
        best_model_name = None
        try:
            best_model_name = predictor.get_model_best() # 获取AutoGluon默认的最佳模型名称
            print(f"\n--- 最佳模型 ('{best_model_name}') 详细信息 ---")

            best_model_hyperparameters = predictor.get_model_hyperparameters(model_name=best_model_name)
            if best_model_hyperparameters:
                print("\n超参数 (Hyperparameters):")
                pprint.pprint(best_model_hyperparameters, indent=2, width=100)

                # 3. 尝试从超参数中找到上下文长度
                # 常见的上下文长度参数名列表
                context_length_keys_to_check = [
                    'context_length',         # 常用于 GluonTS 模型 (如 DeepAR, TFT)
                    'max_encoder_length',     # Transformer 类模型中可能使用
                    'n_lags',                 # 一些统计模型或简单模型可能使用这个，代表回溯的lag数
                    'history_length',         # 另一种可能的名称
                    'lags_sequence',          # 例如 ARIMA, ETS 可能用此间接定义
                    'model_context_length',   # 备选
                    'encoder_length'          # 备选
                ]
                found_context_length_value = None
                found_context_length_key = None

                for key in context_length_keys_to_check:
                    if key in best_model_hyperparameters:
                        found_context_length_value = best_model_hyperparameters[key]
                        found_context_length_key = key
                        break
                    # 有些模型的参数可能嵌套在字典里，例如 'model_kwargs'
                    elif 'model_kwargs' in best_model_hyperparameters and isinstance(best_model_hyperparameters['model_kwargs'], dict):
                        if key in best_model_hyperparameters['model_kwargs']:
                            found_context_length_value = best_model_hyperparameters['model_kwargs'][key]
                            found_context_length_key = f"model_kwargs['{key}']"
                            break
                
                if found_context_length_value is not None:
                    # 如果是 lags_sequence 这样的列表，其长度可能代表上下文
                    if isinstance(found_context_length_value, list) and found_context_length_key in ['lags_sequence', 'n_lags']:
                         # 对于 lags_sequence，通常其最大值或者列表长度可以作为上下文长度的参考
                         # 这里简单取列表长度作为一种可能性，但具体含义需结合模型文档
                        actual_context_val = len(found_context_length_value)
                        print(f"\n>>> 重要：在超参数中找到可能的上下文相关参数 '{found_context_length_key}'，其值为 {found_context_length_value} (列表长度为: {actual_context_val})")
                        print(f"    对于 '{found_context_length_key}'，其确切含义可能需要参考模型文档，但列表长度或最大值常被用作上下文。")
                    else:
                        print(f"\n>>> 重要：在超参数中找到上下文长度参数 '{found_context_length_key}' = {found_context_length_value}")
                        print(f"    您需要的模型上下文长度很可能是: {found_context_length_value}")
                else:
                    print(f"\n警告：未能在最佳模型 '{best_model_name}' 的超参数中直接找到常见的上下文长度参数（如 'context_length', 'max_encoder_length' 等）。")
                    print(f"    请仔细检查上面列出的超参数，或查阅 '{best_model_name}' 模型的具体文档来确定其上下文长度。")
            else:
                print(f"未能获取模型 '{best_model_name}' 的超参数。")

        except Exception as e:
            self.logger.error(f"获取最佳模型 '{best_model_name if best_model_name else 'N/A'}' 的详细信息时出错: {e}", exc_info=True)
            if best_model_name:
                print(f"获取模型 '{best_model_name}' 的详细信息时出错。")
            else:
                print("获取最佳模型名称失败。")

        # 4. 打印 Predictor 的预测长度 (prediction_length) 作为参考
        try:
            pred_len = predictor.prediction_length
            print(f"\n--- Predictor 的预测长度 (prediction_length) ---")
            print(f"    Predictor.prediction_length = {pred_len}")
        except Exception as e:
            self.logger.warning(f"获取 Predictor 的 prediction_length 时出错: {e}")


        # 5. （可选）列出 Predictor 中的所有模型
        try:
            model_names = predictor.get_model_names()
            print(f"\n--- Predictor 中包含的所有模型 ({len(model_names)}个) ---")
            for i, name in enumerate(model_names):
                print(f"    {i+1}. {name}")
        except Exception as e:
            self.logger.warning(f"获取模型列表时出错: {e}")

        print("\n==================================================")
        print("信息打印完毕。")

