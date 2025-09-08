import psycopg2
from psycopg2 import sql # For safe SQL string formatting

# --- 数据库连接信息 ---
# !!! 请务必修改以下信息为您自己的配置 !!!
DB_SETTINGS = {
    "host": "localhost",      # 例如: "localhost" 或您的 TimescaleDB 服务器 IP/域名
    "port": "5432",           # TimescaleDB (PostgreSQL) 的默认端口
    "dbname": "trade2rich", # 您的数据库名称
    "user": "postgres",  # 您的数据库用户名
    "password": "Bb41912#" # 您的数据库密码
}

def execute_query(conn, query, params=None, is_ddl=False):
    """执行SQL查询或命令的辅助函数"""
    try:
        with conn.cursor() as cur:
            if params:
                cur.execute(query, params)
            else:
                cur.execute(query)
        if is_ddl or conn.autocommit is False:
            conn.commit()
        # 打印时将Composed对象转换为字符串以便查看实际SQL（近似）
        actual_sql_sent = query.as_string(conn) if hasattr(query, 'as_string') else str(query)
        print(f"SUCCESS: Executed query/command (first 100 chars): {actual_sql_sent[:100]}...")
    except Exception as e:
        if not is_ddl and conn.autocommit is False:
             conn.rollback()
        actual_sql_sent = query.as_string(conn) if hasattr(query, 'as_string') else str(query)
        print(f"ERROR executing query/command (first 100 chars): {actual_sql_sent[:100]}...")
        print(e)
        raise

def main():
    conn = None
    try:
        print(f"Connecting to database '{DB_SETTINGS['dbname']}' on {DB_SETTINGS['host']}...")
        conn = psycopg2.connect(**DB_SETTINGS)
        print("Successfully connected to the database.")

        print("Ensuring TimescaleDB extension is enabled...")
        execute_query(conn, sql.SQL("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"), is_ddl=True)

        # --- 表: actual_ohlc ---
        table_name_actuals = "actual_ohlc"
        print(f"\n--- Processing table: {table_name_actuals} ---")

        drop_actuals_sql = sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(table_name_actuals))
        execute_query(conn, drop_actuals_sql, is_ddl=True)

        create_actuals_sql = sql.SQL(f"""
        CREATE TABLE {{table_identifier}} (
            time TIMESTAMPTZ NOT NULL,
            open_price NUMERIC,
            high_price NUMERIC,
            low_price NUMERIC,
            close_price NUMERIC,
            PRIMARY KEY (time)
        );
        """).format(table_identifier=sql.Identifier(table_name_actuals)) # CREATE TABLE 用 Identifier
        execute_query(conn, create_actuals_sql, is_ddl=True)

        # ******************** 修改点 START ********************
        # 将 actual_ohlc 转换为超表
        # 使用 sql.Literal 将表名作为字符串字面量传递
        hypertable_actuals_sql = sql.SQL(
            "SELECT create_hypertable({}, 'time', if_not_exists => TRUE, migrate_data => FALSE);"
        ).format(sql.Literal(table_name_actuals)) # 注意这里从 Identifier 改为 Literal
        # ******************** 修改点 END **********************
        execute_query(conn, hypertable_actuals_sql, is_ddl=True)


        # --- 表: predictions_hl ---
        table_name_predictions = "predictions_hl"
        print(f"\n--- Processing table: {table_name_predictions} ---")

        drop_predictions_sql = sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(sql.Identifier(table_name_predictions))
        execute_query(conn, drop_predictions_sql, is_ddl=True)

        create_predictions_sql = sql.SQL(f"""
        CREATE TABLE {{table_identifier}} (
            prediction_generated_time TIMESTAMPTZ NOT NULL,
            target_time TIMESTAMPTZ NOT NULL,
            forecast_horizon SMALLINT NOT NULL CHECK (forecast_horizon >= 1 AND forecast_horizon <= 64),
            predicted_high NUMERIC,
            predicted_low NUMERIC,
            PRIMARY KEY (target_time, prediction_generated_time)
        );
        """).format(table_identifier=sql.Identifier(table_name_predictions)) # CREATE TABLE 用 Identifier
        execute_query(conn, create_predictions_sql, is_ddl=True)

        # ******************** 修改点 START ********************
        # 将 predictions_hl 转换为超表
        # 使用 sql.Literal 将表名作为字符串字面量传递
        hypertable_predictions_sql = sql.SQL(
            "SELECT create_hypertable({}, 'target_time', if_not_exists => TRUE, migrate_data => FALSE);"
        ).format(sql.Literal(table_name_predictions)) # 注意这里从 Identifier 改为 Literal
        # ******************** 修改点 END **********************
        execute_query(conn, hypertable_predictions_sql, is_ddl=True)

        index_predictions_sql = sql.SQL("""
        CREATE INDEX IF NOT EXISTS idx_pred_gen_time_horizon
        ON {} (prediction_generated_time, forecast_horizon);
        """).format(sql.Identifier(table_name_predictions))
        execute_query(conn, index_predictions_sql, is_ddl=True)

        print("\nDatabase tables and hypertables created (or re-created) successfully!")

    except psycopg2.Error as e:
        print("\nA psycopg2 error occurred:")
        if e.pgcode: print(f"PostgreSQL Error Code: {e.pgcode}")
        if e.pgerror: print(f"PostgreSQL Error Message: {e.pgerror}")
        print(f"Detailed Exception: {e}")
    except Exception as e:
        print("\nAn unexpected error occurred:")
        print(e)
    finally:
        if conn:
            conn.close()
            print("\nDatabase connection closed.")

if __name__ == "__main__":
    main()