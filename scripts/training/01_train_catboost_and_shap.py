from __future__ import annotations
import json

import pandas as pd
from sklearn.model_selection import train_test_split
from catboost import CatBoostClassifier, Pool

from configs.settings import (
    DATA_PATH,
    OUT_DIR,
    TARGET_COL,
    FEATURE_COLS,
    CAT_COLS
)
from scripts.evaluation.model_evaluation import eval_split
from scripts.shap_values.shaps import shap_topk
from scripts.utils.data_reading.read_data import read_csv_data



def main() -> None:
    df = read_csv_data(DATA_PATH)

    df["Saving accounts filled"] = df["Saving accounts"].fillna("absent", inplace=False)
    df["Checking account filled"] = df["Checking account"].fillna("absent", inplace=False)

    df.drop(columns=['Saving accounts', 'Checking account'], inplace=True)

    y = (df[TARGET_COL] == 2).astype(int)
    X = df[FEATURE_COLS].copy()

    for c in CAT_COLS:
        X[c] = X[c].astype(str)

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.125, random_state=42, stratify=y_trainval
    )

    split_idx = {
        "train": X_train.index.tolist(),
        "val": X_val.index.tolist(),
        "test": X_test.index.tolist()
    }

    (OUT_DIR / "splits.json").write_text(json.dumps(split_idx, ensure_ascii=False, indent=2))

    cat_feature_indices = [FEATURE_COLS.index(c) for c in CAT_COLS]

    train_pool = Pool(X_train, y_train, cat_features=cat_feature_indices)
    val_pool = Pool(X_val, y_val, cat_features=cat_feature_indices)
    test_pool = Pool(X_test, y_test, cat_features=cat_feature_indices)

    model = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="AUC",
        iterations=3000,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=42,
        verbose=200,
        od_type="Iter",
        od_wait=150
    )

    model.fit(train_pool, eval_set=val_pool, use_best_model=True)

    metrics = [
        eval_split("train", train_pool, y_train, model),
        eval_split("val", val_pool, y_val, model),
        eval_split("test", test_pool, y_test, model)
    ]
    (OUT_DIR / "catboost_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(pd.DataFrame(metrics))

    

    shap_topk(train_pool, model, X_train, "train", FEATURE_COLS, OUT_DIR, k=5)
    shap_topk(val_pool, model, X_val, "val", FEATURE_COLS, OUT_DIR, k=5)
    shap_topk(test_pool, model, X_test, "test", FEATURE_COLS, OUT_DIR, k=5)

    model.save_model(str(OUT_DIR / "catboost_baseline.cbm"))
    print("Saved model to:", OUT_DIR / "catboost_baseline.cbm")


if __name__ == "__main__":
    main()
