from __future__ import annotations
import json
from pathlib import Path
import pandas as pd




CSV = Path("data/raw/german_credit_data_updated.csv")
SPLITS = Path("data/processed/splits.json")
OUT = Path("data/processed/llm_test.jsonl")

TARGET = "Credit Risk"

def row_to_facts(row):
    return (
        f"Age: {row['Age']}. Sex: {row['Sex']}. Job: {row['Job']}. Housing: {row['Housing']}. "
        f"Credit amount: {row['Credit amount']}. Duration (months): {row['Duration']}. "
        f"Purpose: {row['Purpose']}. Savings: {row['Saving accounts filled']}. "
        f"Checking: {row['Checking account filled']}."
    )

def label_text(v):
    return "bad" if int(v) == 2 else "good"

def main():
    df = pd.read_csv(CSV)
    df["Saving accounts filled"] = df["Saving accounts"].fillna("absent", inplace=False)
    df["Checking account filled"] = df["Checking account"].fillna("absent", inplace=False)

    df.drop(columns=['Saving accounts', 'Checking account'], inplace=True)
    df.index = df.index.astype(int)
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    test_ids = splits["test"]

    with OUT.open("w", encoding="utf-8") as f:
        for rid in test_ids:
            row = df.loc[rid]
            prompt = (
                    "You are a credit risk analyst. Classify the client as good or bad credit risk.\n"
                    "Your response MUST contain exactly 2 lines in this exact format:\n"
                    "<thinking>...</thinking>\n"
                    "<answer>good</answer> OR <answer>bad</answer>\n"
                    "Do NOT omit tags. Do NOT output anything else.\n\n"
                    f"Client profile: {row_to_facts(row)}"
                    )
            rec = {"row_id": int(rid), "label": label_text(row[TARGET]), "prompt": prompt}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Saved:", OUT, "n=", len(test_ids))

if __name__ == "__main__":
    main()
    