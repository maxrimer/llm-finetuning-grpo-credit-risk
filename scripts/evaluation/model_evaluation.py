import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score




def eval_split(name: str, 
               pool: Pool, 
               y_true: pd.Series,
               model: CatBoostClassifier) -> dict:
        p = model.predict_proba(pool)[:, 1]
        pred = (p >= 0.5).astype(int)
        return {
            "split": name,
            "auc": float(roc_auc_score(y_true, p)),
            "pr_auc": float(average_precision_score(y_true, p)),
            "acc": float(accuracy_score(y_true, pred))
        }