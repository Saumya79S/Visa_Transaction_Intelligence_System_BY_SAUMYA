# train_model.py
# Usage: python train_model.py
# Reads data/creditcard.csv, trains a RandomForest baseline,
# saves model + scaler in model/, and prints evaluation plots.

import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, roc_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()

SEED = 42
DATA_PATH = "data/creditcard.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    # dataset columns: V1..V28, Time, Amount, Class
    return df

def prepare_features(df):
    # Simple features:
    X = df.drop(columns=["Class"])
    y = df["Class"].values

    # Scale Time and Amount (V1..V28 are already PCA'd in Kaggle dataset)
    scaler = StandardScaler()
    X[["Time", "Amount"]] = scaler.fit_transform(X[["Time", "Amount"]])
    return X, y, scaler

def train_model(X_train, y_train):
    # RandomForest with class_weight to handle imbalance
    rf = RandomForestClassifier(n_estimators=120, class_weight='balanced', random_state=SEED, n_jobs=-1)
    rf.fit(X_train, y_train)
    return rf

def evaluate(model, X_test, y_test):
    y_proba = model.predict_proba(X_test)[:,1]
    y_pred = (y_proba >= 0.5).astype(int)
    print("Classification Report:\n", classification_report(y_test, y_pred, digits=4))
    auc = roc_auc_score(y_test, y_proba)
    print("ROC-AUC:", round(auc,4))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"))
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(6,4))
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0,1],[0,1],"--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title("ROC Curve")
    plt.legend()
    plt.savefig(os.path.join(MODEL_DIR, "roc_curve.png"))
    plt.close()

def main():
    print("Loading data...")
    df = load_data()
    X, y, scaler = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    print("Training RandomForest...")
    model = train_model(X_train, y_train)

    print("Evaluating on test set...")
    evaluate(model, X_test, y_test)

    # Save artifacts
    joblib.dump(model, os.path.join(MODEL_DIR, "fraud_model_rf.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"Saved model & scaler to {MODEL_DIR}/")

if __name__ == "__main__":
    main()
