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
    events = pd.read_sql("SELECT * FROM events", conn, index_col=params['events_index_col'])
    category_tree = pd.read_sql("SELECT * FROM category_tree", conn, index_col=params['category_tree_index_col'])
    item_properties = pd.read_sql("SELECT * FROM item_properties", conn, index_col=params['item_properties_index_col'])

    os.makedirs('data', exist_ok=True)
    events.to_csv('data/events.csv', index=True)
    category_tree.to_csv('data/category_tree.csv', index=True)
    item_properties.to_csv('data/item_properties.csv', index=True)

    conn.dispose()

if __name__ == '__main__':
    load_data()