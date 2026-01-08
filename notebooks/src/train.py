import argparse
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model_out", required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    target = "survived"
    X = df.drop(columns=[target])
    y = df[target]

    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]

    preprocess = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                              ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )

    model = Pipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=400))])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    acc = accuracy_score(yte, pred)
    print("Test Accuracy:", acc)

    out_dir = Path(args.model_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir/"model.joblib")
    (out_dir/"metrics.json").write_text(f'{{"accuracy": {acc}}}')

if __name__ == "__main__":
    main()
