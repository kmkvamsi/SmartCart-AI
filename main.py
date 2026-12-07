
from src.data_loader import load_data
from src.data_cleaning import clean_data, save_data
from src.recommendation import create_recommendation_model
from src.customer_segmentation import segment_customers


def main():

    print("\nCUSTOMER DATA LOADING")
    df = load_data()

    print("\nDATA CLEANING")
    cleaned_df = clean_data(df)
    save_data(cleaned_df)

    print("\nPRODUCT RECOMMENDATION")
    purchase_matrix, similarity_matrix = create_recommendation_model()

    product = purchase_matrix.columns[0]

    print("\nSelected Product:", product)
    print("\nRecommended Products:")
    print(
        similarity_matrix[product]
        .drop(product)
        .sort_values(ascending=False)
        .head(5)
    )

    print("\nCUSTOMER SEGMENTATION")
    segment_customers()

    print("\nSMARTCART AI EXECUTED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
