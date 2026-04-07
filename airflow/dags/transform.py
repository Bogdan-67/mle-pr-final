# dags/transform.py
# Загрузка данных, трансформация, генерация признаков и сохранение

from airflow.decorators import dag, task
import pendulum
from steps.messages import send_telegram_success_message, send_telegram_failure_message
from dotenv import load_dotenv

load_dotenv()

@dag(
    schedule_interval='@daily',
    start_date=pendulum.datetime(2025, 1, 1, tz='UTC'),
    catchup=True,
    on_success_callback=send_telegram_success_message,
    on_failure_callback=send_telegram_failure_message,
    tags=['ETL']
)
def transform():
    from airflow.providers.postgres.hooks.postgres import PostgresHook
    import pandas as pd
    
    @task
    def load_events(ds_start, ds_end):
        hook = PostgresHook('ecom_db')
        sql = f"""
            SELECT * FROM events 
            WHERE timestamp >= '{ds_start}' AND timestamp < '{ds_end}'
        """
        return hook.get_pandas_df(sql)
    
    @task
    def load_category_tree():
        hook = PostgresHook('ecom_db')
        sql = "SELECT * FROM category_tree"
        return hook.get_pandas_df(sql)
    
    @task
    def load_item_properties():
        hook = PostgresHook('ecom_db')
        sql = f"""
            SELECT * FROM item_properties
        """
        return hook.get_pandas_df(sql)

    @task
    def transform_data(events, category_tree, item_properties):
        return events

    @task
    def save_data(data):
        hook = PostgresHook('ecom_db')
        data.to_sql('data_store', hook.get_sqlalchemy_engine(), if_exists='append', index=False)

    events = load_events("{{ data_interval_start }}", "{{ data_interval_end }}")
    props = load_item_properties()
    categories = load_category_tree()
    transformed_data = transform_data(events, categories, props)
    save_data(transformed_data)

transform()
