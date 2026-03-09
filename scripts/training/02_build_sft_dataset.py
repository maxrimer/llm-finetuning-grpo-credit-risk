from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Any

import pandas as pd
import yaml


DATA_PATH = Path("data/raw/german_credit_data_updated.csv") 
SPLITS_PATH = Path("data/processed/splits.json")
SHAP_TRAIN_PATH = Path("data/processed/shap_top5_train.parquet")
SHAP_VAL_PATH = Path("data/processed/shap_top5_val.parquet")
TEMPLATES_PATH = Path("configs/reasoning_templates.yaml")

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Credit Risk"
CAT_COLS = ["Sex", "Job", "Housing", "Purpose", "Saving accounts filled", "Checking account filled"]


PROMPT_VARIANTS = [
    "Ты кредитный риск-аналитик. По данным клиента оцени, относится ли он к группе good или bad, и объясни решение.",
    "Оцени кредитный риск клиента (good/bad). Дай пошаговое рассуждение и итоговый ответ.",
    "Классифицируй клиента по кредитному риску (good/bad) и обоснуй решение.",
    "Определи, является ли клиент хорошим или плохим заемщиком (good/bad) на основе профиля клиента. Объясни."
]


def load_templates() -> Dict[str, Any]:
    with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def label_to_text(y_bad: int) -> str:
    # y_bad: 1 = bad, 0 = good
    return "bad" if int(y_bad) == 1 else "good"


def row_to_facts(row: pd.Series) -> str:
    # делаем простое нейтральное описание фактов
    parts = [
        f"Возраст: {row['Age']}.",
        f"Пол: {row['Sex']}.",
        f"Работа (категория): {row['Job']}.",
        f"Жильё: {row['Housing']}.",
        f"Сумма кредита: {row['Credit amount']}.",
        f"Срок кредита (месяцы): {row['Duration']}.",
        f"Цель кредита: {row['Purpose']}.",
        f"Сбережения: {row['Saving accounts filled']}.",
        f"Текущий счёт: {row['Checking account filled']}.",
    ]
    return " ".join(parts)


def feature_explanation(feature: str, direction: str, value: str, templates: Dict[str, Any]) -> str:
    # direction: increases_bad / decreases_bad
    block = templates.get(feature, {}).get(direction, {})

    if isinstance(block, dict) and value in block:
        return block[value]

    if isinstance(block, dict) and "default" in block:
        return block["default"]

    # fallback
    return "Этот фактор влияет на риск (по модели)."


def shap_group_to_thinking(shap_rows: pd.DataFrame, templates: Dict[str, Any]) -> str:
    steps: List[str] = []
    for i, r in enumerate(shap_rows.itertuples(index=False), start=1):
        expl = feature_explanation(
            feature=r.feature,
            direction=r.direction,
            value=str(r.feature_value),
            templates=templates,
        )
        steps.append(f"{i}. {r.feature} = {r.feature_value}. {expl}")

    return "<thinking>\n" + "\n".join(steps) + "\n</thinking>"


def answer_block(y_bad: int) -> str:
    label = label_to_text(y_bad)
    return f"<answer>\nИтог: {label}.\n</answer>"


def build_split(df: pd.DataFrame, shap_topk: pd.DataFrame, split_name: str, out_path: Path) -> None:
    templates = load_templates()

    # сгруппируем shap по row_id
    grouped = shap_topk.sort_values(["row_id", "rank"]).groupby("row_id")

    records: List[Dict[str, Any]] = []
    for row_id, grp in grouped:
        row = df.loc[row_id]

        facts = row_to_facts(row)
        y_bad = int(row[TARGET_COL] == 2)

        for pv_i, prompt in enumerate(PROMPT_VARIANTS, start=1):
            user = f"{prompt}\n\nПрофиль клиента: {facts}\n\nОтвет дай строго в формате <thinking>...</thinking> и <answer>...</answer>."
            thinking = shap_group_to_thinking(grp, templates)
            answer = answer_block(y_bad)
            assistant = f"{thinking}\n{answer}"

            records.append({
                "id": f"{split_name}_{row_id}_p{pv_i}",
                "row_id": int(row_id),
                "label": label_to_text(y_bad),
                "messages": [
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
            })

    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(records)} examples -> {out_path}")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["Saving accounts filled"] = df["Saving accounts"].fillna("absent", inplace=False)
    df["Checking account filled"] = df["Checking account"].fillna("absent", inplace=False)

    df.drop(columns=['Saving accounts', 'Checking account'], inplace=True)
    # гарантируем, что индекс = исходные row_id
    df.index = df.index.astype(int)

    # делаем категории строками (на будущее)
    for c in CAT_COLS:
        df[c] = df[c].astype(str)

    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))

    train_ids = set(splits["train"])
    val_ids = set(splits["val"])

    shap_train = pd.read_parquet(SHAP_TRAIN_PATH)
    shap_val = pd.read_parquet(SHAP_VAL_PATH)

    shap_train = shap_train[shap_train["row_id"].isin(train_ids)]
    shap_val = shap_val[shap_val["row_id"].isin(val_ids)]

    build_split(
        df=df,
        shap_topk=shap_train,
        split_name="train",
        out_path=OUT_DIR / "sft_train.jsonl",
    )
    build_split(
        df=df,
        shap_topk=shap_val,
        split_name="val",
        out_path=OUT_DIR / "sft_val.jsonl",
    )


if __name__ == "__main__":
    main()
