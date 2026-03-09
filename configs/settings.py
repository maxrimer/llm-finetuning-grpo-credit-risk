from pathlib import Path




DATA_PATH = Path("data/raw/german_credit_data_updated.csv") 
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COL = "Credit Risk"

FEATURE_COLS = [
    "Age",
    "Sex",
    "Job",
    "Housing",
    "Credit amount",
    "Duration",
    "Purpose",
    "Saving accounts filled",
    "Checking account filled",
]

CAT_COLS = ["Sex", "Job", "Housing", "Purpose", "Saving accounts filled", "Checking account filled"]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]
