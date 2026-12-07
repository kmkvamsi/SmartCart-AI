
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "data" / "processed" / "cleaned_data.csv"


def create_recommendation_model():

    df = pd.read_csv(INPUT_PATH)

    purchase_matrix = df.pivot_table(
        index="CustomerID",
        columns="Description",
        values="Quantity",
        aggfunc="sum",
        fill_value=0
    )

    similarity_matrix = cosine_similarity(purchase_matrix.T)

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=purchase_matrix.columns,
        columns=purchase_matrix.columns
    )

    print("Recommendation model created!")
    print("Customers:", purchase_matrix.shape[0])
    print("Products:", purchase_matrix.shape[1])

    return purchase_matrix, similarity_df


def recommend_products(product, similarity_df, number=5):

    if product not in similarity_df.columns:
        return []

    recommendations = similarity_df[product].sort_values(
        ascending=False
    ).drop(product)

    return recommendations.head(number)


def recommend_for_customer(customer_id, purchase_matrix, similarity_df, number=5):

    if customer_id not in purchase_matrix.index:
        return []

    purchased_products = purchase_matrix.loc[customer_id]
    purchased_products = purchased_products[purchased_products > 0]

    scores = similarity_df[purchased_products.index].dot(
        purchased_products
    )

    scores = scores / purchased_products.sum()

    scores = scores.drop(purchased_products.index, errors="ignore")

    return scores.sort_values(ascending=False).head(number)


if __name__ == "__main__":

    purchase_matrix, similarity_df = create_recommendation_model()

    customer_id = purchase_matrix.index[0]

    print("\nCustomer ID:", customer_id)
    print("\nPersonalized Recommendations:")
    print(recommend_for_customer(
        customer_id,
        purchase_matrix,
        similarity_df
    ))
