
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"


def clean_data(df):

    df = df.drop_duplicates()
    df = df.dropna(subset=["CustomerID"])

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df = df[~df["InvoiceNo"].str.startswith("C")]

    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

    print("Data cleaning completed!")
    print("Cleaned Dataset Shape:", df.shape)

    return df


def save_data(df):

    df.to_csv(OUTPUT_PATH, index=False)
    print("Cleaned data saved successfully!")


if __name__ == "__main__":

    from src.data_loader import load_data

    df = load_data()
    cleaned_df = clean_data(df)
    save_data(cleaned_df)
