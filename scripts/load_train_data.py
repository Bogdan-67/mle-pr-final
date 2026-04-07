import os
from sqlalchemy import create_engine
from dotenv import load_dotenv
import yaml
import pandas as pd

def create_connection():
    load_dotenv()
    conn = create_engine(os.environ.get('CONNECTION_STRING'), connect_args={'sslmode':'require'})
    return conn

# Загрузка подготовленных для обучения данных
def load_data():
    with open('params.yaml', 'r') as f:
        params = yaml.safe_load(f)

    conn = create_connection()
    train_data = pd.read_sql("SELECT * FROM data_store", conn, index_col=params['data_store_index_col'])

    os.makedirs('data', exist_ok=True)
    train_data.to_csv('data/train_data.csv', index=True)

    conn.dispose()

if __name__ == '__main__':
    load_data()