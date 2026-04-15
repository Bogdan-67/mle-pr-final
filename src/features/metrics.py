from sklearn.metrics import ndcg_score
import numpy as np
import pandas as pd

def calculate_ranking_metrics(candidates_tested: pd.DataFrame, k: int = 5) -> tuple[float, float, float]:
    """
    Чистый подсчет метрик ранжировщика (Ranker Metrics).
    Оценивает, насколько хорошо CatBoost отсортировал выданных ему кандидатов.

    Args:
        candidates_tested: датафрейм с кандидатами для ранжирования
        k: количество рекомендаций для подсчета метрик
    
    Returns:
        precision: Precision@K
        recall: Recall@K
        ndcg: NDCG@K
    """
    # 1. Оставляем только тех пользователей, у которых в пуле кандидатов
    # есть хотя бы один правильный ответ (target=1)
    users_with_positives = candidates_tested.groupby('user_id')['target'].sum()
    valid_users = users_with_positives[users_with_positives > 0].index
    
    recs = candidates_tested[candidates_tested['user_id'].isin(valid_users)].copy()
    
    # Сортируем выдачу CatBoost
    recs = recs.sort_values(['user_id', 'cb_score'], ascending=[True, False])
    top_k = recs.groupby('user_id').head(k)
    
    # --- Precision@K ---
    precision = top_k.groupby('user_id')['target'].mean().mean()
    
    # --- Ranker Recall@K ---
    # Из тех правильных ответов, что БЫЛИ В КАНДИДАТАХ, сколько CatBoost поднял в Топ-K?
    available_positives = users_with_positives[valid_users]
    hits_in_top_k = top_k.groupby('user_id')['target'].sum()
    
    hits_in_top_k = hits_in_top_k.reindex(valid_users, fill_value=0)
    recall = (hits_in_top_k / available_positives).mean()
    
    # --- Ranker NDCG@K ---
    def get_user_ndcg(group):
        y_true = group['target'].values
        y_pred = group['cb_score'].values
        
        if len(y_true) < k:
            y_true = np.pad(y_true, (0, k - len(y_true)), 'constant')
            y_pred = np.pad(y_pred, (0, k - len(y_pred)), 'constant', constant_values=-np.inf)
            
        return ndcg_score([y_true], [y_pred], k=k)
        
    ndcg = recs.groupby('user_id').apply(get_user_ndcg).mean()
    
    return precision, recall, ndcg