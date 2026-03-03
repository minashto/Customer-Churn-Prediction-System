import pandas as pd
import os


def load_data():
    file_path = os.path.join("data", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    df = pd.read_csv(file_path)
    return df


def clean_data(df):
    # Drop customerID (not useful for modeling)
    df = df.drop("customerID", axis=1)

    # Convert TotalCharges to numeric (some values are blank)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Drop rows with missing values
    df = df.dropna()

    # Convert target variable to binary
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    return df


if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)

    print("After Cleaning:")
    print("Shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())