# dags/train.py

from src.features.build_features import train_test_split_events
from airflow.decorators import dag, task
import pendulum
from steps.messages import send_telegram_success_message, send_telegram_failure_message
from dotenv import load_dotenv
from airflow.providers.postgres.hooks.postgres import PostgresHook
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.environ['AIRFLOW_HOME'], 'src'))
from src.models.top_popular import generate_top_popular
from src.models.train_als import train_als_model
from src.models.train_bm25 import train_bm25_model
from src.models.candidates import generate_candidates, split_candidates
from src.models.train_ranker import train_catboost_ranker
from src.features.build_encoders import build_encoders
from src.features.split_events import train_test_split_events

load_dotenv()

@dag(
    schedule_interval='@weekly',
    start_date=pendulum.datetime(2025, 1, 1, tz='UTC'),
    catchup=False,
    on_success_callback=send_telegram_success_message,
    on_failure_callback=send_telegram_failure_message,
    tags=['Train', 'MLOps']
)
def train():
    
    @task
    def load_data_for_train():
        hook = PostgresHook('flats_db')
        conn = hook.get_conn()

        events = pd.read_sql("SELECT * FROM events_cleaned", conn)
        user_features = pd.read_sql("SELECT * FROM user_features", conn)
        item_features = pd.read_sql("SELECT * FROM item_features", conn)
        item_props = pd.read_sql("SELECT * FROM item_properties", conn)
        interaction_features = pd.read_sql("SELECT * FROM interaction_features", conn)
        conn.close()

        os.makedirs('/tmp/ml_data', exist_ok=True)
        events.to_parquet('/tmp/ml_data/events.parquet')
        user_features.to_parquet('/tmp/ml_data/user_features.parquet')
        item_features.to_parquet('/tmp/ml_data/item_features.parquet')
        interaction_features.to_parquet('/tmp/ml_data/interaction_features.parquet')
        item_props.to_parquet('/tmp/ml_data/item_props.parquet')
        return '/tmp/ml_data'

    @task
    def step_build_encoders(data_path):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        items = pd.read_parquet(f'{data_path}/item_props.parquet')
        encoders_dir = f'{data_path}/encoders'
        build_encoders(events, items, encoders_dir)
        return encoders_dir

    @task
    def step_generate_top_popular(data_path):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        generate_top_popular(events, output_path=f'{data_path}/top_popular.parquet')

    @task   
    def step_train_als(data_path, encoders_dir):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        train_als_model(events, encoders_dir, artifacts_dir=f'{data_path}/artifacts', 
                        models_dir=f'{data_path}/models', 
                        candidates_path=f'{data_path}/als_candidates.parquet')

    @task
    def step_train_bm25(data_path, encoders_dir):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        item_props = pd.read_parquet(f'{data_path}/item_props.parquet')
        train_bm25_model(events, item_props, encoders_dir, candidates_path=f'{data_path}/bm25_candidates.parquet')

    @task
    def generate_candidates(data_path):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        als_candidates = pd.read_parquet(f'{data_path}/als_candidates.parquet')
        bm25_candidates = pd.read_parquet(f'{data_path}/bm25_candidates.parquet')
        top_popular = pd.read_parquet(f'{data_path}/top_popular.parquet')
        
        # Объединяем кандидатов
        candidates_path = generate_candidates(events, als_candidates, bm25_candidates, top_popular)
        return candidates_path

    @task
    def split_events(data_path):
        events = pd.read_parquet(f'{data_path}/events.parquet')
        train_events, test_events, val_events = train_test_split_events(events)
        return train_events, test_events, val_events

    @task
    def extract_features(data_path, train_events, test_events):
        from src.features.build_features import get_user_features, get_item_features, get_interaction_features
        # Train фичи
        history_for_train = train_events.copy()
        user_features_train = get_user_features(history_for_train)
        item_features_train = get_item_features(history_for_train, pd.read_parquet(f'{data_path}/item_props.parquet'))
        interaction_features_train = get_interaction_features(history_for_train)

        # Test фичи
        history_for_test = pd.concat([train_events, test_events]).copy()
        user_features_test = get_user_features(history_for_test)
        item_features_test = get_item_features(history_for_test, pd.read_parquet(f'{data_path}/item_props.parquet'))
        interaction_features_test = get_interaction_features(history_for_test)

        user_features_train.to_parquet(f'{data_path}/user_features_train.parquet')
        item_features_train.to_parquet(f'{data_path}/item_features_train.parquet')
        interaction_features_train.to_parquet(f'{data_path}/interaction_features_train.parquet')

        user_features_test.to_parquet(f'{data_path}/user_features_test.parquet')
        item_features_test.to_parquet(f'{data_path}/item_features_test.parquet')
        interaction_features_test.to_parquet(f'{data_path}/interaction_features_test.parquet')
        
        return data_path

    @task
    def prepare_data_for_ranker(data_path, candidates_path, train_events, test_events, val_events):
        # Загружаем все данные
        candidates = pd.read_parquet(candidates_path)

        candidates_for_train_path, candidates_for_test_path = split_candidates(candidates, train_events, test_events, val_events,
                                                features_dir=data_path,
                                                candidates_train_path=f'{data_path}/candidates_for_train.parquet',
                                                candidates_test_path=f'{data_path}/candidates_for_test.parquet')

        return candidates_for_train_path, candidates_for_test_path

    @task
    def train_ranker(data_path, candidates_for_train_path, candidates_for_test_path):
        candidates_for_train = pd.read_parquet(candidates_for_train_path)
        candidates_for_test = pd.read_parquet(candidates_for_test_path)
        
        ranker_model = train_catboost_ranker(candidates_for_train, candidates_for_test, artifacts_path=data_path)
        
        return ranker_model

    data_dir = load_data_for_train()
    encoders_dir = step_build_encoders(data_dir)
    step_train_als(data_dir, encoders_dir)
    step_train_bm25(data_dir, encoders_dir)
    candidates_path = generate_candidates(data_dir)
    train_events, events_labels, val_events = split_events(data_dir)
    extract_features(data_dir, train_events, events_labels)
    candidates_for_train_path, candidates_for_test_path = prepare_data_for_ranker(data_dir, candidates_path, train_events, test_events, val_events)
    model = train_ranker(data_dir, candidates_for_train_path, candidates_for_test_path)

train()
