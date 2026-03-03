import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import joblib

from data_preprocessing import load_data, clean_data


def build_pipeline(df):
    X = df.drop("Churn", axis=1)
    y = df["Churn"]

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
        ]
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=2000, class_weight="balanced"))
    ])

    return pipeline, X, y


if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)

    pipeline, X, y = build_pipeline(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    # Confusion Matrix Heatmap
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    print("Model Evaluation:\n")
    print(classification_report(y_test, y_pred))

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    roc_auc = roc_auc_score(y_test, y_prob)
    print("ROC-AUC Score:", round(roc_auc, 3))

    plt.figure(figsize=(8,5))
    sns.histplot(y_prob, bins=20, kde=True, color="skyblue")
    plt.title("Churn Probability Distribution")
    plt.xlabel("Predicted Churn Probability")
    plt.ylabel("Number of Customers")
    plt.tight_layout()
    plt.savefig("churn_probability_histogram.png")
    plt.show()

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/churn_model.pkl")
    print("\nModel saved successfully!")