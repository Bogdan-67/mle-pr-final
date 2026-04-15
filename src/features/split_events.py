import pandas as pd
import yaml
import os

def train_test_split_events(events: pd.DataFrame, 
                            quantile: float = 0.8, 
                            quantile_for_labels: float = 0.5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Разделяет события на обучающую, валидационную и тестовую выборки.
    
    Args:
        events: DataFrame с событиями
        quantile: Квантиль для разделения на обучающую и тестовую выборки
        quantile_for_labels: Квантиль для разделения на валидационную и тестовую выборки
    
    Returns:
        Кортеж из трех DataFrame: train_events, events_labels, events_val
    """
    
    split_timestamp = events['timestamp'].quantile(quantile)

    train_events = events[events['timestamp'] < split_timestamp]
    test_events = events[events['timestamp'] >= split_timestamp]

    split_date_for_labels = test_events['timestamp'].quantile(quantile_for_labels)

    split_date_labels_idx = test_events['timestamp'] < split_date_for_labels
    events_labels = test_events[split_date_labels_idx]
    events_val = test_events[~split_date_labels_idx]

    return train_events, events_labels, events_val

if __name__ == '__main__':
    params = yaml.safe_load(open('params.yaml'))
    
    events = pd.read_parquet(params['events_path'])
    train_events, events_labels, events_val = train_test_split_events(events)

    os.makedirs(params['train_dir'], exist_ok=True)
    train_events.to_parquet(params['train_events_path'], index=False)
    events_labels.to_parquet(params['events_labels_path'], index=False)
    events_val.to_parquet(params['events_val_path'], index=False)