"""Preprocessing otomatis dataset Telco Customer Churn.

Tahapannya sama dengan notebook eksperimen, dalam bentuk fungsi.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
RAW_PATH = BASE_DIR.parent / "telco_raw" / "telco.csv"
OUTPUT_DIR = BASE_DIR / "telco_preprocessing"
TARGET = "Churn"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(path=RAW_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()
    # TotalCharges berisi spasi untuk pelanggan baru (tenure = 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df = df.drop(columns="customerID").drop_duplicates().reset_index(drop=True)
    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df


def split_and_transform(df, test_size=0.2, random_state=42):
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    categorical = [c for c in X.columns if c not in NUMERIC]
    transformer = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False), categorical),
        ],
        verbose_feature_names_out=False,
    )
    # fit hanya pada data latih agar tidak terjadi data leakage
    train = pd.DataFrame(transformer.fit_transform(X_train),
                         columns=transformer.get_feature_names_out()).astype(float)
    test = pd.DataFrame(transformer.transform(X_test),
                        columns=transformer.get_feature_names_out()).astype(float)
    train[TARGET] = y_train.to_numpy()
    test[TARGET] = y_test.to_numpy()
    return train, test, transformer


def preprocess(raw_path=RAW_PATH, output_dir=OUTPUT_DIR):
    """Jalankan seluruh tahapan dan kembalikan (train, test) siap latih."""
    train, test, transformer = split_and_transform(clean_data(load_data(raw_path)))
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)
    joblib.dump(transformer, output_dir / "preprocessor.joblib")
    return train, test


if __name__ == "__main__":
    train_df, test_df = preprocess()
    print(f"train: {train_df.shape}, test: {test_df.shape}")
