import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"
OUTPUT_PATH = BASE_DIR / "outputs" / "customer_segments.csv"


def segment_customers():

    df = pd.read_csv(INPUT_PATH)

    customer_data = df.groupby("CustomerID").agg({
        "TotalAmount": "sum",
        "Quantity": "sum",
        "Description": "nunique",
        "InvoiceNo": "nunique"
    })

    customer_data.columns = [
        "TotalSpending",
        "TotalQuantity",
        "UniqueProducts",
        "TotalOrders"
    ]

    log_data = np.log1p(customer_data)

    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(log_data)

    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    customer_data["Cluster"] = model.fit_predict(scaled_data)

    customer_data.to_csv(OUTPUT_PATH)

    print("Customer segmentation completed!")
    print("\nCustomer Groups:")
    print(customer_data["Cluster"].value_counts().sort_index())

    print("\nCluster Summary:")
    print(customer_data.groupby("Cluster").mean().round(2))

    print("\nSaved to:", OUTPUT_PATH)

    return customer_data


if __name__ == "__main__":
    segment_customers()