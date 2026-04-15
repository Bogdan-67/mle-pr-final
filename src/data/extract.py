import os
from sqlalchemy import create_engine
from dotenv import load_dotenv
import yaml
import pandas as pd

def create_connection():
    load_dotenv()
    conn = create_engine(os.environ.get('CONNECTION_STRING'), connect_args={'sslmode':'require'})
    return conn

# Загрузка исходных данных
def load_data():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)

    conn = create_connection()
    events = pd.read_sql("SELECT * FROM events_cleaned", conn, index_col=params['events_index_col'])
    category_tree = pd.read_sql("SELECT * FROM category_tree", conn, index_col=params['category_tree_index_col'])
    item_properties = pd.read_sql("SELECT * FROM items_cleaned", conn, index_col=params['item_properties_index_col'])

    os.makedirs(params['data_raw_dir'], exist_ok=True)
    events.to_parquet(params['events_path'], index=True)
    category_tree.to_parquet(params['category_tree_path'], index=True)
    item_properties.to_parquet(params['items_path'], index=True)

    conn.dispose()

if __name__ == '__main__':
    load_data()