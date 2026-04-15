import numpy as np
import pandas as pd
import yaml
import os

def get_user_features(events: pd.DataFrame) -> pd.DataFrame:
    """
    Извлекает признаки пользователя из событий.
    
    Args:
        events: DataFrame с событиями
        
    Returns:
        DataFrame с признаками пользователя
    """
    df = events.copy()

    # Извлечение признаков времени
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['is_evening'] = df['hour'].between(18, 23).astype(int)
    df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)

    features = df.groupby('user_id').agg(
        total_events=("timestamp", 'count'),
        user_first_action_time=("timestamp", 'min'),
        user_last_action_time=("timestamp", 'max'),
        items_viewed=("item_id", 'nunique'),
        user_evening_ratio=("is_evening", 'mean'),
        user_weekend_ratio=("is_weekend", 'mean')
    )

    # Подсчет количества событий каждого типа и времени их последнего совершения
    event_pivot = df.groupby(['user_id', 'event'])['timestamp'].agg(['count', 'max']).unstack('event')

    # Переименовываем столбцы и страхуемся от отсутствия какого-либо типа события
    for ev in ['view', 'addtocart', 'transaction']:
        if ('count', ev) in event_pivot.columns:
            features[f'user_{ev}_count'] = event_pivot[('count', ev)]
            features[f'user_last_{ev}_time'] = event_pivot[('max', ev)]
        else:
            features[f'user_{ev}_count'] = 0
            features[f'user_last_{ev}_time'] = np.nan
            
    features.fillna({f'user_{ev}_count': 0 for ev in ['view', 'addtocart', 'transaction']}, inplace=True)

    # Производные признаки: конверсия, корзина и время неактивности
    features['explorer_rate'] = features['user_addtocart_count'] / features['user_view_count'].replace(0, 1)
    features['actual_user_cart_count'] = (features['user_addtocart_count'] - features['user_transaction_count']).clip(lower=0)

    global_max_ts = df['timestamp'].max()
    features['user_last_activity_diff'] = (global_max_ts - features['user_last_action_time']) / (1000 * 60 * 60) # в часах

    # Любимый час активности (Мода)
    hour_mode = df.groupby('user_id')['hour'].apply(lambda x: x.value_counts().index[0]).rename('user_active_hour_mode')
    features = features.join(hour_mode)

    # --- Сессионные признаки ---
    df = df.sort_values(['user_id', 'timestamp'])
    df['time_diff'] = df.groupby('user_id')['timestamp'].diff()

    session_threshold = 10 * 60 * 1000 # 10 минут
    df['new_session_mark'] = (df['time_diff'] > session_threshold) | (df['time_diff'].isna())
    df['session_id'] = df.groupby('user_id')['new_session_mark'].cumsum()

    session_info = df.groupby(['user_id', 'session_id']).agg(
        session_start=('timestamp', 'min'),
        session_end=('timestamp', 'max'),
        clicks=('timestamp', 'count')
    )
    session_info['duration'] = (session_info['session_end'] - session_info['session_start']) / 1000 # в секундах

    user_session_stats = session_info.groupby('user_id').agg(
        avg_session_duration=('duration', 'mean'),
        avg_session_clicks=('clicks', 'mean')
    )

    features = features.join(user_session_stats)

    # Для session_velocity возьмем интенсивность кликов пользователя за последние 15 минут его истории
    last_15_min_mark = features['user_last_action_time'] - (15 * 60 * 1000)
    df_last_15m = df.merge(last_15_min_mark.rename('threshold'), on='user_id')
    velocity = df_last_15m[df_last_15m['timestamp'] >= df_last_15m['threshold']].groupby('user_id').size().rename('user_last_session_velocity')

    features = features.join(velocity).fillna({'user_last_session_velocity': 0})

    return features.reset_index()

def get_item_features(events: pd.DataFrame, item_properties: pd.DataFrame) -> pd.DataFrame:
    """
    Извлекает признаки товара из событий.
    
    Args:
        events: DataFrame с событиями
        item_properties: DataFrame с признаками товара
        
    Returns:
        DataFrame с признаками товара
    """
    df = events.copy()
    
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
    df['hour'] = df['datetime'].dt.hour
    df['day_of_week'] = df['datetime'].dt.dayofweek
    df['is_evening'] = df['hour'].between(18, 23).astype(int)
    
    global_max_ts = df['timestamp'].max()
    day_ms = 24 * 60 * 60 * 1000
    week_ms = 7 * day_ms

	# Возраст каждого события в днях относительно конца датасета
    df['days_ago'] = (global_max_ts - df['timestamp']) / day_ms
    
    features = df.groupby('item_id').agg(
        popularity=("user_id", 'nunique'),
        item_evening_popularity=("is_evening", 'mean') # Покупают ли чаще вечером
    )
    
    # Типы событий по товарам
    event_pivot = df.groupby(['item_id', 'event'])['timestamp'].agg(['count', 'max']).unstack('event')
    
    for ev in['view', 'addtocart', 'transaction']:
        if ('count', ev) in event_pivot.columns:
            features[f'item_{ev}_count'] = event_pivot[('count', ev)]
            features[f'item_last_{ev}_time'] = event_pivot[('max', ev)]
        else:
            features[f'item_{ev}_count'] = 0
            features[f'item_last_{ev}_time'] = np.nan
            
    features.fillna({f'item_{ev}_count': 0 for ev in ['view', 'addtocart', 'transaction']}, inplace=True)
    features.rename(columns={'item_transaction_count': 'total_transaction_count'}, inplace=True)
    
    # Конверсия из просмотра в корзину
    features['cart_conversion'] = features['item_addtocart_count'] / features['item_view_count'].replace(0, 1)
    
    # Всплески по дням недели
    dow_mode = df.groupby('item_id')['day_of_week'].apply(lambda x: x.value_counts().index[0] if not x.empty else -1).rename('item_day_of_week_peak')
    features = features.join(dow_mode)
    
    # Активность за последний день/неделю
    df_last_day = df[df['timestamp'] >= (global_max_ts - day_ms)]
    df_last_week = df[df['timestamp'] >= (global_max_ts - week_ms)]
    
    for prefix, tmp_df in zip(['last_day', 'last_week'], [df_last_day, df_last_week]):
        pivot = tmp_df.groupby(['item_id', 'event']).size().unstack('event', fill_value=0)
        for ev in ['view', 'addtocart', 'transaction']:
            if ev in pivot.columns:
                features[f'{prefix}_{ev}_count'] = pivot[ev]
            else:
                features[f'{prefix}_{ev}_count'] = 0
                
    # Свойства товаров
    if item_properties is not None and not item_properties.empty:
        prop_item_col = 'item_id' if 'item_id' in item_properties.columns else 'itemid'
        
        props_max_ts = item_properties.groupby(prop_item_col)['timestamp'].max().rename('last_props_change')
        props_count = item_properties.groupby(prop_item_col)['property'].nunique().rename('properties_count') # Разнообразие свойств
        
        features = features.join(props_max_ts).join(props_count)
        
    item_ts_features = get_item_ts_features(events)
    features = features.join(item_ts_features)

    return features.reset_index()

def get_item_ts_features(events: pd.DataFrame) -> pd.DataFrame:
    """
    Извлекает временные признаки товара из событий.
    
    Args:
        events: DataFrame с событиями
        
    Returns:
        DataFrame с временными признаками товара
    """
    df = events.copy()
    
    global_max_ts = df['timestamp'].max()
    ms_in_day = 1000 * 60 * 60 * 24
    
    # Возраст каждого события в днях относительно конца датасета
    df['days_ago'] = (global_max_ts - df['timestamp']) / ms_in_day
    
    # 1. Непрерывное Экспоненциальное Сглаживание (Continuous EMA)
    # Используем формулу радиоактивного распада.
    # Период полураспада (half-life): через сколько дней вес события падает в 2 раза.
    hl_short = 3.0   # Быстрый тренд (3 дня)
    hl_long = 14.0   # Медленный тренд (14 дней)
    
    # Считаем веса событий
    df['weight_short'] = np.exp(-np.log(2) / hl_short * df['days_ago'])
    df['weight_long'] = np.exp(-np.log(2) / hl_long * df['days_ago'])
    
    # Применяем веса к событиям
    for ev in ['view', 'addtocart']:
        is_event = (df['event'] == ev).astype(float)
        df[f'{ev}_ema_short'] = is_event * df['weight_short']
        df[f'{ev}_ema_long'] = is_event * df['weight_long']
        
    # 2. Оконные агрегации (Окна для расчета ускорения/моментума)
    # Сравниваем последнюю неделю (w1) с предыдущей (w2)
    df['is_w1'] = (df['days_ago'] <= 7).astype(float)
    df['is_w2'] = ((df['days_ago'] > 7) & (df['days_ago'] <= 14)).astype(float)
    
    for ev in['view', 'addtocart']:
        is_event = (df['event'] == ev).astype(float)
        df[f'{ev}_w1'] = is_event * df['is_w1']
        df[f'{ev}_w2'] = is_event * df['is_w2']

    # Агрегация (Схлопываем до уровня item_id)
    aggs = {
        'view_ema_short': 'sum',
        'view_ema_long': 'sum',
        'addtocart_ema_short': 'sum',
        'addtocart_ema_long': 'sum',
        'view_w1': 'sum',
        'view_w2': 'sum',
        'addtocart_w1': 'sum',
        'addtocart_w2': 'sum',
    }
    
    ts_features = df.groupby('item_id').agg(aggs)
    
    # 3. Вычисление производных TS признаков (Осцилляторы и Тренды)
    
    # MACD (Moving Average Convergence Divergence) аналог:
    # Разница между быстрым и медленным EMA. 
    # Нормируем медленную кривую коэффициентом (hl_short / hl_long), 
    # так как интеграл длинного окна накапливает больше сырой массы.
    macd_norm_factor = hl_short / hl_long
    ts_features['item_view_macd'] = ts_features['view_ema_short'] - (ts_features['view_ema_long'] * macd_norm_factor)
    ts_features['item_cart_macd'] = ts_features['addtocart_ema_short'] - (ts_features['addtocart_ema_long'] * macd_norm_factor)
    
    # Тренд / Моментум (во сколько раз выросла активность)
    # +1 используется как сглаживание Лапласа, чтобы избежать деления на ноль
    ts_features['item_view_momentum'] = ts_features['view_w1'] / (ts_features['view_w2'] + 1.0)
    ts_features['item_cart_momentum'] = ts_features['addtocart_w1'] / (ts_features['addtocart_w2'] + 1.0)
    
    # Бинарные флаги: товар "хайпует" (сильный всплеск просмотров) или "умирает" (резкое падение)
    ts_features['item_is_trending_up'] = (ts_features['item_view_momentum'] >= 2.0).astype(int)
    ts_features['item_is_trending_down'] = (ts_features['item_view_momentum'] <= 0.5).astype(int)

    ts_features = ts_features.rename(columns={
        'view_ema_short': 'item_view_ema_3d',
        'view_ema_long': 'item_view_ema_14d',
        'addtocart_ema_short': 'item_cart_ema_3d',
        'addtocart_ema_long': 'item_cart_ema_14d'
    })
    
    cols_to_keep =[
        'item_view_ema_3d', 'item_view_ema_14d', 'item_view_macd',
        'item_cart_ema_3d', 'item_cart_ema_14d', 'item_cart_macd',
        'item_view_momentum', 'item_cart_momentum',
        'item_is_trending_up', 'item_is_trending_down'
    ]
    
    return ts_features[cols_to_keep].reset_index()

def get_interaction_features(events: pd.DataFrame) -> pd.DataFrame:
    """
    Извлекает признаки взаимодействия пользователя с товаром.
    
    Args:
        events: DataFrame с событиями
        
    Returns:
        DataFrame с признаками взаимодействия
    """
    df = events.copy()

    # Общие взаимодействия пары (user_id, item_id)
    features = df.groupby(['user_id', 'item_id']).agg(
        user_item_total_events=("timestamp", 'count'),
        user_item_first_interaction=("timestamp", 'min'),
        user_item_last_interaction=("timestamp", 'max')
    )

    # Разбивка взаимодействий по типам (views, carts, transactions для каждой пары)
    pivot = df.groupby(['user_id', 'item_id', 'event']).size().unstack('event', fill_value=0)

    for ev in ['view', 'addtocart', 'transaction']:
        if ev in pivot.columns:
            features[f'user_item_{ev}_count'] = pivot[ev]
        else:
            features[f'user_item_{ev}_count'] = 0
            
    # Время прошедшее с последнего взаимодействия с этим товаром
    global_max_ts = df['timestamp'].max()
    features['user_item_last_interaction_diff'] = (global_max_ts - features['user_item_last_interaction']) / (1000 * 60 * 60)
            
    return features.reset_index()


def process_event_target(events: pd.DataFrame) -> pd.DataFrame:
    """
    Группирует историю и считает взвешенный feedback_score для каждой пары пользователь-товар.
    
    Args:
        events: DataFrame с событиями
        
    Returns:
        DataFrame с целевой переменной
    """
    events = events.copy()
    cart_additions = events[events['event'] == 'addtocart'][['user_id', 'item_id']]
    cart_additions['target'] = 1

    user_item_feedback = events.groupby(['user_id', 'item_id'])['event_weight_weighted'].sum().reset_index()
    user_item_feedback.columns = ['user_id', 'item_id', 'feedback_score']

    user_item_feedback = user_item_feedback.merge(cart_additions, on=['user_id', 'item_id'], how='left')

    user_item_feedback['target'] = user_item_feedback['target'].fillna(0)

    return user_item_feedback


def merge_features(candidates: pd.DataFrame, 
                         user_features: pd.DataFrame, 
                         item_features: pd.DataFrame, 
                         interaction_features: pd.DataFrame) -> pd.DataFrame:
    """
    Объединяет признаки пользователей, товаров и взаимодействий с кандидатами.
    
    Args:
        candidates: DataFrame с кандидатами
        user_features: DataFrame с признаками пользователей
        item_features: DataFrame с признаками товаров
        interaction_features: DataFrame с признаками взаимодействий
        
    Returns:
        DataFrame с признаками для обучения
    """
    print(f"Размер кандидатов до слияния: {candidates.shape}")
    
    df = pd.merge(candidates, user_features, on='user_id', how='left')
    df = pd.merge(df, item_features, on='item_id', how='left')
    df = pd.merge(df, interaction_features, on=['user_id', 'item_id'], how='left')
    
    df = df.fillna(0)
    
    print(f"Размер после слияния: {df.shape}")
    return df

if __name__ == '__main__':
    with open("params.yaml", "r") as f:
        params = yaml.safe_load(f)

    items = pd.read_parquet(params['items_path'])
    
    train_events = pd.read_parquet(params['train_events_path'])
    events_labels = pd.read_parquet(params['events_labels_path'])
    
    history_for_test = pd.concat([train_events, events_labels]).copy()

    user_features_train = get_user_features(train_events)
    user_features_test = get_user_features(history_for_test)
    
    item_features_train = get_item_features(train_events, items)
    item_features_test = get_item_features(history_for_test, items)
    
    interaction_features_train = get_interaction_features(train_events)
    interaction_features_test = get_interaction_features(history_for_test)

    os.makedirs(params['features_dir'], exist_ok=True)
    
    user_features_train.to_parquet(params['user_features_train_path'], index=False)
    user_features_test.to_parquet(params['user_features_test_path'], index=False)
    
    item_features_train.to_parquet(params['item_features_train_path'], index=False)
    item_features_test.to_parquet(params['item_features_test_path'], index=False)
    
    interaction_features_train.to_parquet(params['interaction_features_train_path'], index=False)
    interaction_features_test.to_parquet(params['interaction_features_test_path'], index=False)
    