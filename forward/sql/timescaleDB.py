import psycopg2
import psycopg2.extras # For extras like execute_values for batch insert efficiency
from datetime import datetime, timezone, timedelta
import yaml # 用于读取YAML配置文件
import os

class TimescaleDBHandler:
    def __init__(self, config_file_name='sql.yaml'):
        """
        初始化数据库连接。
        会自动从指定的YAML配置文件中读取数据库设置。
        :param config_file_name: YAML配置文件的名称（应与Python脚本在同一目录，或提供完整/相对路径）。
        """
        self.db_settings = self._load_db_config(config_file_name)
        self.conn = None
        try:
            self.conn = psycopg2.connect(**self.db_settings)
            self.conn.autocommit = False # 控制事务，对于写入操作更安全
            print(f"Successfully connected to database '{self.db_settings.get('dbname', 'N/A')}'.")
        except psycopg2.Error as e:
            print(f"Error connecting to TimescaleDB: {e}")
            raise
        except Exception as e:
            print(f"An unexpected error occurred during connection: {e}")
            raise

    def _load_db_config(self, config_file_name):
        """从YAML文件加载数据库配置"""
        # 尝试从脚本所在目录加载配置文件
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, config_file_name)

        try:
            with open(config_path, 'r') as f:
                config_data = yaml.safe_load(f)
            if 'timescaledb' not in config_data:
                raise ValueError(f"YAML configuration file '{config_path}' is missing the 'timescaledb' section.")
            # 检查必要的键是否存在
            required_keys = ['host', 'port', 'dbname', 'user', 'password']
            for key in required_keys:
                if key not in config_data['timescaledb']:
                    raise ValueError(f"Key '{key}' is missing in the 'timescaledb' section of '{config_path}'.")
            return config_data['timescaledb']
        except FileNotFoundError:
            print(f"ERROR: Configuration file '{config_path}' not found.")
            raise
        except yaml.YAMLError as e:
            print(f"ERROR: Failed to parse YAML configuration file '{config_path}': {e}")
            raise
        except ValueError as e:
            print(f"ERROR: Configuration error: {e}")
            raise
        except Exception as e:
            print(f"An unexpected error occurred while loading DB config: {e}")
            raise

    def _execute_command(self, query, params=None, is_many=False):
        """
        内部辅助函数，用于执行非查询命令（INSERT, UPDATE, DELETE等）。
        """
        if not self.conn or self.conn.closed:
            print("Database connection is closed. Cannot execute command.")
            # 尝试重新连接，或者抛出异常，取决于需求
            # self.conn = psycopg2.connect(**self.db_settings) # 示例：尝试重连
            # self.conn.autocommit = False
            # print("Reconnected to the database.")
            raise psycopg2.InterfaceError("Database connection closed.")

        try:
            with self.conn.cursor() as cur:
                if is_many:
                    psycopg2.extras.execute_values(cur, query, params)
                else:
                    cur.execute(query, params)
                self.conn.commit()
            return True
        except psycopg2.Error as e:
            self.conn.rollback()
            print(f"ERROR executing command: {e}")
            # 可以考虑记录更详细的SQL和参数用于调试
            # print(f"Query: {str(query)[:200]}, Params: {str(params)[:200]}")
            return False
        except Exception as e:
            self.conn.rollback()
            print(f"General ERROR executing command: {e}")
            return False

    def _execute_query(self, query, params=None, fetch_one=False, fetch_all=False):
        """
        内部辅助函数，用于执行SELECT查询。
        """
        if not self.conn or self.conn.closed:
            print("Database connection is closed. Cannot execute query.")
            raise psycopg2.InterfaceError("Database connection closed.")
        try:
            with self.conn.cursor(cursor_factory=psycopg2.extras.DictCursor) as cur:
                cur.execute(query, params)
                if fetch_one:
                    return cur.fetchone()
                if fetch_all:
                    return cur.fetchall()
        except psycopg2.Error as e:
            print(f"ERROR executing query: {e}")
        except Exception as e:
            print(f"General ERROR executing query: {e}")
        return None

    def insert_actual_ohlc(self, time_dt: datetime, open_price: float, high_price: float, low_price: float, close_price: float, asset_id: str = None):
        """
        插入单条实际OHLC数据。如果指定时间的数据已存在，则不执行任何操作。
        :param time_dt: datetime对象，表示K线开始时间 (建议使用带时区UTC的datetime)
        :param open_price: 开盘价
        :param high_price: 最高价
        :param low_price: 最低价
        :param close_price: 收盘价
        :param asset_id: (可选) 资产ID
        """
        # 确保时间戳精确到秒，去除毫秒，以匹配可能的数据库存储或比较精度
        time_dt_cleaned = time_dt.replace(microsecond=0)

        if asset_id:
            query = """
                INSERT INTO actual_ohlc (time, open_price, high_price, low_price, close_price, asset_id)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (time, asset_id) DO NOTHING;
            """
            params = (time_dt_cleaned, open_price, high_price, low_price, close_price, asset_id)
        else:
            query = """
                INSERT INTO actual_ohlc (time, open_price, high_price, low_price, close_price)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (time) DO NOTHING;
            """
            params = (time_dt_cleaned, open_price, high_price, low_price, close_price)

        # print(f"Attempting to insert actual OHLC for time: {time_dt_cleaned}") # 调试时可打开
        return self._execute_command(query, params)

    def insert_predictions_batch(self, prediction_generated_time_dt: datetime, predictions_data: list, asset_id: str = None):
        """
        批量插入一个批次（例如64分钟）的预测数据。
        如果特定生成时间下的特定目标时间的预测已存在，则不执行任何操作。
        :param prediction_generated_time_dt: datetime对象，本次预测的生成时间
        :param predictions_data: 包含预测数据的列表，每个元素是一个元组或列表，
                                 格式为 (forecast_horizon, predicted_high, predicted_low)
        :param asset_id: (可选) 资产ID
        """
        if not predictions_data:
            # print("No prediction data provided to insert.") # 调试时可打开
            return True # 没有数据也算成功（无操作）

        # 确保时间戳精确到秒，去除毫秒
        pred_gen_time_cleaned = prediction_generated_time_dt.replace(microsecond=0)

        records_to_insert = []
        for horizon, pred_high, pred_low in predictions_data:
            target_time_dt = (pred_gen_time_cleaned + timedelta(minutes=int(horizon))).replace(microsecond=0)
            if asset_id:
                records_to_insert.append((
                    pred_gen_time_cleaned, target_time_dt, horizon, pred_high, pred_low, asset_id
                ))
            else:
                records_to_insert.append((
                    pred_gen_time_cleaned, target_time_dt, horizon, pred_high, pred_low
                ))

        if asset_id:
            query = """
                INSERT INTO predictions_hl (
                    prediction_generated_time, target_time, forecast_horizon,
                    predicted_high, predicted_low, asset_id
                ) VALUES %s
                ON CONFLICT (target_time, prediction_generated_time, asset_id) DO NOTHING;
            """
        else:
            query = """
                INSERT INTO predictions_hl (
                    prediction_generated_time, target_time, forecast_horizon,
                    predicted_high, predicted_low
                ) VALUES %s
                ON CONFLICT (target_time, prediction_generated_time) DO NOTHING;
            """
        # print(f"Attempting to insert batch of {len(records_to_insert)} predictions generated at: {pred_gen_time_cleaned}") # 调试时可打开
        return self._execute_command(query, records_to_insert, is_many=True)

    # --- 查询方法示例 ---
    def get_actuals_for_period(self, start_dt: datetime, end_dt: datetime, asset_id: str = None):
        """查询指定时间范围内的实际OHLC数据 (按时间升序)"""
        start_dt_cleaned = start_dt.replace(microsecond=0)
        end_dt_cleaned = end_dt.replace(microsecond=0)
        if asset_id:
            query = """
                SELECT * FROM actual_ohlc
                WHERE asset_id = %s AND time >= %s AND time <= %s
                ORDER BY time ASC;
            """
            params = (asset_id, start_dt_cleaned, end_dt_cleaned)
        else:
            query = """
                SELECT * FROM actual_ohlc
                WHERE time >= %s AND time <= %s
                ORDER BY time ASC;
            """
            params = (start_dt_cleaned, end_dt_cleaned)
        return self._execute_query(query, params, fetch_all=True)

    def get_latest_actual(self, asset_id: str = None):
        """获取最新的实际OHLC数据"""
        if asset_id:
            query = "SELECT * FROM actual_ohlc WHERE asset_id = %s ORDER BY time DESC LIMIT 1;"
            params = (asset_id,)
        else:
            query = "SELECT * FROM actual_ohlc ORDER BY time DESC LIMIT 1;"
            params = None
        return self._execute_query(query, params, fetch_one=True)

    def get_predictions_for_target_time(self, target_dt: datetime, asset_id: str = None):
        """获取针对特定目标时间的所有预测（可能由不同时间点生成）"""
        target_dt_cleaned = target_dt.replace(microsecond=0)
        if asset_id:
            query = """
                SELECT * FROM predictions_hl
                WHERE asset_id = %s AND target_time = %s
                ORDER BY prediction_generated_time DESC;
            """
            params = (asset_id, target_dt_cleaned)
        else:
            query = """
                SELECT * FROM predictions_hl
                WHERE target_time = %s
                ORDER BY prediction_generated_time DESC;
            """
            params = (target_dt_cleaned,)
        return self._execute_query(query, params, fetch_all=True)

    def get_latest_predictions_for_run(self, prediction_generated_dt: datetime = None, asset_id: str = None):
        """
        获取某一次特定运行生成的所有64个预测点，或者最新一次运行的所有预测。
        :param prediction_generated_dt: 指定的预测生成时间。如果为None，则获取最新的。
        """
        params_list = []
        if prediction_generated_dt:
            gen_time_condition = "p.prediction_generated_time = %s"
            params_list.append(prediction_generated_dt.replace(microsecond=0))
        else:
            latest_gen_time_query_part = "SELECT MAX(prediction_generated_time) FROM predictions_hl"
            sub_params_list = []
            if asset_id:
                latest_gen_time_query_part += " WHERE asset_id = %s"
                sub_params_list.append(asset_id)

            latest_gen_time_row = self._execute_query(latest_gen_time_query_part, tuple(sub_params_list) if sub_params_list else None, fetch_one=True)

            if latest_gen_time_row and latest_gen_time_row[0]:
                gen_time_condition = "p.prediction_generated_time = %s"
                params_list.append(latest_gen_time_row[0])
            else:
                return [] # 没有找到预测

        base_query = f"""
            SELECT p.prediction_generated_time, p.target_time, p.forecast_horizon,
                   p.predicted_high, p.predicted_low
            FROM predictions_hl p
            WHERE {gen_time_condition}
        """
        if asset_id:
            base_query += " AND p.asset_id = %s"
            params_list.append(asset_id)

        base_query += " ORDER BY p.forecast_horizon ASC;"
        return self._execute_query(base_query, tuple(params_list), fetch_all=True)

    def get_prediction_and_actual(self, target_dt: datetime, prediction_generated_dt: datetime = None, asset_id: str = None):
        """
        获取特定目标时间的实际值，以及（可选的特定生成时间的或最新的）预测值。
        主要用于比对。
        :param target_dt: 目标比较时间
        :param prediction_generated_dt: 如果指定，则获取此时间生成的预测；否则获取针对 target_dt 的最新预测。
        """
        target_dt_cleaned = target_dt.replace(microsecond=0)

        actual_query_part = "SELECT time, open_price, high_price, low_price, close_price FROM actual_ohlc WHERE time = %s"
        actual_params = [target_dt_cleaned]
        if asset_id:
            actual_query_part += " AND asset_id = %s"
            actual_params.append(asset_id)
        actual_data = self._execute_query(actual_query_part, tuple(actual_params), fetch_one=True)

        pred_params = [target_dt_cleaned]
        pred_query_part_list = [
            "SELECT prediction_generated_time, target_time, forecast_horizon, predicted_high, predicted_low",
            "FROM predictions_hl",
            "WHERE target_time = %s"
        ]

        if prediction_generated_dt:
            pred_query_part_list.append("AND prediction_generated_time = %s")
            pred_params.append(prediction_generated_dt.replace(microsecond=0))
        if asset_id:
            pred_query_part_list.append("AND asset_id = %s")
            pred_params.append(asset_id)

        if not prediction_generated_dt: # 如果没有指定生成时间，则取最新的
            pred_query_part_list.append("ORDER BY prediction_generated_time DESC LIMIT 1")

        pred_query_final = " ".join(pred_query_part_list)
        pred_data = self._execute_query(pred_query_final, tuple(pred_params), fetch_one=True)

        return {"actual": actual_data, "prediction": pred_data}

    def close(self):
        """关闭数据库连接"""
        if self.conn and not self.conn.closed:
            self.conn.close()
            print("Database connection closed.")
        elif self.conn and self.conn.closed:
            # print("Database connection was already closed.") # 调试时可打开
            pass
        else:
            # print("No active database connection to close.") # 调试时可打开
            pass

    def __enter__(self):
        # 支持 with 语句
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # 支持 with 语句，确保连接关闭
        self.close()

