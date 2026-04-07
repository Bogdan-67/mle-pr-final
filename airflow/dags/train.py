# dags/train.py

from airflow.decorators import dag, task
import pendulum
from steps.messages import send_telegram_success_message, send_telegram_failure_message
from dotenv import load_dotenv

load_dotenv()

@dag(
    schedule_interval='@daily',
    start_date=pendulum.datetime(2025, 1, 1, tz='UTC'),
    catchup=False,
    on_success_callback=send_telegram_success_message,
    on_failure_callback=send_telegram_failure_message,
    tags=['train']
)
def train():
    from airflow.providers.postgres.hooks.postgres import PostgresHook
    import pandas as pd
    
    @task
    def load_data():
        hook = PostgresHook('flats_db')
        conn = hook.get_conn()
        sql = """SELECT * FROM data_store"""
        df = pd.read_sql(sql, conn)
        conn.close()
        return df
    
    @task
    def train_model(data):
        pass

    @task
    def save_model(model):
        pass

    data = load_data()
    model = train_model(data)
    save_model(model)

train()
