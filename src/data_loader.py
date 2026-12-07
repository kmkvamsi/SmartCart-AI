
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Online Retail.xlsx"


def load_data():

    df = pd.read_excel(DATA_PATH)

    print("Dataset loaded successfully!")
    print("Dataset Shape:", df.shape)
    print(df.head())

    return df


if __name__ == "__main__":
    load_data()
