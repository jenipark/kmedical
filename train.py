import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

DATA_DIR = Path("data")
TRAIN_PATH = DATA_DIR / "training_pairs.csv"

def main():
    df = pd.read_csv(TRAIN_PATH)

    base_cols = ["distance_km", "rating", "reviews_count", "is_night_open"]
    cat_cols = ["symptom_category", "user_language"]
    onehot_cols = [c for c in df.columns if c.startswith("spec_") or c.startswith("lang_")]

    X = df[base_cols + cat_cols + onehot_cols].copy()
    y = df["is_recommended"].astype(int)

    X = pd.get_dummies(X, columns=cat_cols, drop_first=False)
    feature_cols = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    print(classification_report(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, proba))

    Path("artifacts").mkdir(exist_ok=True)
    joblib.dump(model, "artifacts/model.joblib")
    joblib.dump(feature_cols, "artifacts/feature_cols.joblib")

if __name__ == "__main__":
    main()
