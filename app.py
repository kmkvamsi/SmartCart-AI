
import streamlit as st
import pandas as pd

from src.recommendation import (
    create_recommendation_model,
    recommend_products,
    recommend_for_customer
)

from src.customer_segmentation import segment_customers


st.set_page_config(
    page_title="SmartCart AI",
    page_icon="🛒",
    layout="wide"
)


@st.cache_resource
def load_recommendation_model():
    return create_recommendation_model()


@st.cache_data
def load_customer_segments():
    return segment_customers()


purchase_matrix, similarity_matrix = load_recommendation_model()
customer_data = load_customer_segments()


st.sidebar.title("🛒 SmartCart AI")
st.sidebar.write("AI-Powered Retail Analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Product Recommendations",
        "Personalized Recommendations",
        "Customer Segmentation"
    ]
)


st.title("SmartCart AI")
st.caption("Intelligent Product Recommendations and Customer Analytics")

if page == "Dashboard":

    st.subheader("Business Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", f"{len(purchase_matrix):,}")
    col2.metric("Total Products", f"{len(purchase_matrix.columns):,}")
    col3.metric("Customer Segments", customer_data["Cluster"].nunique())

    st.divider()

    st.subheader("Customer Distribution")

    cluster_counts = customer_data["Cluster"].value_counts().sort_index()

    st.bar_chart(cluster_counts)

    st.subheader("Customer Insights")

    summary = customer_data.groupby("Cluster").mean().round(2)

    st.dataframe(summary, use_container_width=True)


elif page == "Product Recommendations":

    st.subheader("Product Recommendation Engine")

    product = st.selectbox(
        "Choose a product",
        purchase_matrix.columns
    )

    if st.button("Generate Recommendations"):

        recommendations = recommend_products(
            product,
            similarity_matrix
        )

        if len(recommendations) > 0:

            result = recommendations.reset_index()
            result.columns = ["Recommended Product", "Similarity Score"]

            st.success("Recommendations generated successfully!")
            st.dataframe(result, use_container_width=True)

        else:
            st.warning("No recommendations found.")


elif page == "Personalized Recommendations":

    st.subheader("Personalized Shopping Experience")

    customer_id = st.selectbox(
        "Choose Customer ID",
        purchase_matrix.index
    )

    if st.button("Generate Personalized Recommendations"):

        purchased = purchase_matrix.loc[customer_id]
        purchased = purchased[purchased > 0]

        st.write("Previously Purchased Products")

        st.dataframe(
            purchased.rename("Quantity").reset_index(),
            use_container_width=True
        )

        recommendations = recommend_for_customer(
            customer_id,
            purchase_matrix,
            similarity_matrix
        )

        st.write("Recommended Products")

        if len(recommendations) > 0:

            result = recommendations.reset_index()
            result.columns = ["Recommended Product", "Recommendation Score"]

            st.success("Personalized recommendations generated!")
            st.dataframe(result, use_container_width=True)

        else:
            st.warning("No recommendations found.")


elif page == "Customer Segmentation":

    st.subheader("Customer Segmentation Analysis")

    col1, col2 = st.columns(2)

    col1.metric("Total Customers", f"{len(customer_data):,}")
    col2.metric("Total Segments", customer_data["Cluster"].nunique())

    st.write("Customer Distribution")

    cluster_counts = customer_data["Cluster"].value_counts().sort_index()
    st.bar_chart(cluster_counts)

    st.write("Segment Performance")

    summary = customer_data.groupby("Cluster").mean().round(2)
    st.dataframe(summary, use_container_width=True)

    selected_cluster = st.selectbox(
        "Explore a customer segment",
        sorted(customer_data["Cluster"].unique())
    )

    filtered_customers = customer_data[
        customer_data["Cluster"] == selected_cluster
    ]

    st.write("Customers in Selected Segment")
    st.dataframe(filtered_customers, use_container_width=True)


st.divider()

st.caption("SmartCart AI | Built using Python, Pandas, Scikit-learn and Streamlit")
