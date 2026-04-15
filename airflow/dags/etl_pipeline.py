# dags/transform.py
# Загрузка данных, трансформация, генерация признаков и сохранение

from airflow.decorators import dag, task
import pendulum
from airflow.providers.postgres.hooks.postgres import PostgresHook
from steps.messages import send_telegram_success_message, send_telegram_failure_message
from dotenv import load_dotenv
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.environ['AIRFLOW_HOME'], 'src'))
from src.features.build_features import get_user_features, get_item_features, get_item_ts_features, get_interaction_features

load_dotenv()

@dag(
    schedule_interval='@daily',
    start_date=pendulum.datetime(2025, 1, 1, tz='UTC'),
    catchup=True,
    on_success_callback=send_telegram_success_message,
    on_failure_callback=send_telegram_failure_message,
    tags=['ETL', 'Features']
)
def transform():
    
    @task
    def extract_and_clean_events(data_interval_start: str, data_interval_end: str):
        hook = PostgresHook('ecom_db')

        # 1. Переводим даты из Airflow (ISO-строки) в UNIX миллисекунды (BIGINT)
        # pd.to_datetime понимает любой формат дат, а .timestamp() дает секунды (умножаем на 1000)
        start_ms = int(pd.to_datetime(data_interval_start).timestamp() * 1000)
        end_ms = int(pd.to_datetime(data_interval_end).timestamp() * 1000)

        sql = f"""
            SELECT * FROM events 
            WHERE timestamp >= {start_ms} AND timestamp < {end_ms}
        """
        events = hook.get_pandas_df(sql)

        if events.empty:
            print(f"Нет данных за период с {data_interval_start} по {data_interval_end}")
            return False

        event_weights = {
            'transaction': 5,
            'addtocart': 3,
            'view': 1
        }
        events['event_weight'] = events['event'].map(event_weights).fillna(0)

        events = events.rename(columns={'visitorid': 'user_id', 'itemid': 'item_id'})

        is_duplicates = events.duplicated()
        print("Удалено дубликатов:", is_duplicates.sum())
        events = events[~is_duplicates].reset_index(drop=True)

        events = events.dropna(subset=['timestamp', 'user_id', 'item_id', 'event'], ignore_index=True)

        events.to_sql('events_cleaned', hook.get_sqlalchemy_engine(), if_exists='append', index=False)
        
        return True

    @task
    def extract_and_clean_items(data_interval_start: str, data_interval_end: str):
        hook = PostgresHook('ecom_db')

        # 1. Переводим даты из Airflow (ISO-строки) в UNIX миллисекунды (BIGINT)
        # pd.to_datetime понимает любой формат дат, а .timestamp() дает секунды (умножаем на 1000)
        start_ms = int(pd.to_datetime(data_interval_start).timestamp() * 1000)
        end_ms = int(pd.to_datetime(data_interval_end).timestamp() * 1000)

        sql = f"""
            SELECT * FROM item_properties 
            WHERE timestamp >= {start_ms} AND timestamp < {end_ms}
        """
        item_props = hook.get_pandas_df(sql)

        if item_props.empty:
            print(f"Нет данных за период с {data_interval_start} по {data_interval_end}")
            return False

        items = item_props.rename(columns={'itemid': 'item_id'})

        is_duplicates = items.duplicated()
        print("Удалено дубликатов:", is_duplicates.sum())
        items = items[~is_duplicates].reset_index(drop=True)

        items = items.dropna(subset=['timestamp', 'item_id'], ignore_index=True)

        items.to_sql('items_cleaned', hook.get_sqlalchemy_engine(), if_exists='append', index=False)
        
        return True

    @task
    def calculate_and_store_features(extract_status: bool, ds=None):
        if not extract_status:
            print("Пропуск шага расчета фич из-за отсутствия данных")
            return

        hook = PostgresHook('ecom_db')
        engine = hook.get_sqlalchemy_engine()
        
        events = pd.read_sql("SELECT * FROM events_cleaned", engine)
        item_props = pd.read_sql("SELECT * FROM item_properties", engine)
        
        # генерим фичи
        user_features = get_user_features(events)
        item_features = get_item_features(events, item_props)
        item_ts_features = get_item_ts_features(events)
        interaction_features = get_interaction_features(events)
        
        item_features_full = pd.merge(item_features, item_ts_features, on='item_id', how='left')
        
        # добавляем дату расчета
        calc_date = pd.to_datetime(ds)
        user_features['calc_date'] = calc_date
        item_features_full['calc_date'] = calc_date
        interaction_features['calc_date'] = calc_date

        # сохраняем во feature store
        user_features.to_sql('fs_user_features', engine, if_exists='append', index=False)
        item_features_full.to_sql('fs_item_features', engine, if_exists='append', index=False)
        interaction_features.to_sql('fs_interaction_features', engine, if_exists='append', index=False)

    done_extract = extract_and_clean_events(
        data_interval_start="{{ data_interval_start }}", 
        data_interval_end="{{ data_interval_end }}"
    )
    extract_and_clean_items(
        data_interval_start="{{ data_interval_start }}", 
        data_interval_end="{{ data_interval_end }}"
    )
    calculate_and_store_features(done_extract, ds="{{ ds }}")

transform()
