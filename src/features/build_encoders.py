import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import yaml

def build_encoders(events: pd.DataFrame, items: pd.DataFrame, save_path: str) -> pd.DataFrame:
    """
    Обучение User Encoder и Item Encoder
    
    Args:
        events: DataFrame с событиями
        items: DataFrame с свойствами товаров
        save_path: Путь для сохранения энкодеров
    
    Returns:
        user_encoder: Обученный User Encoder
        item_encoder: Обученный Item Encoder
    """
    os.makedirs(save_path, exist_ok=True)
    
    print("1. Обучение User Encoder...")
    user_encoder = LabelEncoder().fit(events['user_id'])
    print("2. Обучение Item Encoder...")
    events_items = set(events['item_id'].unique()) if events is not None else set()
    property_items = set(items['item_id'].unique()) if items is not None else set()
    all_items = list(events_items | property_items)
    
    item_encoder = LabelEncoder()
    item_encoder.fit(all_items)
    
    user_enc_path = os.path.join(save_path, 'user_encoder.pkl')
    item_enc_path = os.path.join(save_path, 'item_encoder.pkl')
    
    joblib.dump(user_encoder, user_enc_path)
    joblib.dump(item_encoder, item_enc_path)
    
    print(f"Энкодеры сохранены в {save_path}")
    return save_path

if __name__ == "__main__":
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    events_df = pd.read_parquet(params['events_path'])
    item_props_df = pd.read_parquet(params['items_path'])

    os.makedirs(params['encoders_path'], exist_ok=True)
    
    build_encoders(events_df, item_props_df, params['encoders_path'])