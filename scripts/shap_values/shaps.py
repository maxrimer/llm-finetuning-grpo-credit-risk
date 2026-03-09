from typing import List

import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool


# --- SHAP per-row ---
def shap_topk(pool: Pool, 
              model: CatBoostClassifier,
              X_part: pd.DataFrame, 
              split_name: str, 
              feature_cols: List[str],
              out_dir: str,
              k: int = 5) -> pd.DataFrame:
    shap_vals = model.get_feature_importance(pool, type="ShapValues")
    shap_vals = shap_vals[:, :-1]

    abs_shap = np.abs(shap_vals)
    topk_idx = np.argsort(abs_shap, axis=1)[:, ::-1][:, :k] 

    rows = []
    for i in range(X_part.shape[0]):
        row_id = int(X_part.index[i])
        for rank in range(k):
            f_idx = int(topk_idx[i, rank])
            feature = feature_cols[f_idx]
            shap_v = float(shap_vals[i, f_idx])
            direction = "increases_bad" if shap_v > 0 else "decreases_bad"
            rows.append({
                "row_id": row_id,
                "split": split_name,
                "rank": rank + 1,
                "feature": feature,
                "feature_value": str(X_part.iloc[i, f_idx]),
                "shap_value": shap_v,
                "direction": direction,
            })

    out = pd.DataFrame(rows)
    out_path = out_dir / f"shap_top{k}_{split_name}.parquet"
    out.to_parquet(out_path, index=False)
    print(f"Saved: {out_path}")
    return out
