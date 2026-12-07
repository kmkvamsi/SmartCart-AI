# SmartCart AI – Product Recommendation System

SmartCart AI is a machine learning-based e-commerce recommendation system that suggests relevant products to customers based on purchasing patterns and analyzes customer behavior using K-Means clustering.

## Features

- Product-to-product recommendations
- Personalized product recommendations based on customer purchase history
- Customer segmentation using K-Means clustering
- Interactive Streamlit dashboard
- Customer purchase behavior analysis

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Excel Dataset

## Machine Learning Algorithms

### 1. Item-Based Collaborative Filtering

- Creates a customer-product purchase matrix.
- Calculates product similarity using cosine similarity.
- Recommends products similar to a selected product.
- Generates personalized recommendations by combining similarities to products a customer has purchased.

### 2. K-Means Clustering

- Groups customers based on spending, quantity purchased, product variety, and number of orders.
- Applies log transformation to reduce feature skewness.
- Uses StandardScaler for feature scaling.
- Divides customers into four clusters.

## Dataset

The project uses the Online Retail dataset from the UCI Machine Learning Repository.

Original dataset: 541,909 transactions.

After preprocessing: 392,692 transactions.

Customers analyzed: 4,338.

Products analyzed: 3,877.

## Project Structure

```text
SMARTCART AI/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_cleaning.py
│   ├── recommendation.py
│   └── customer_segmentation.py
│
├── outputs/
│   └── customer_segments.csv
│
├── app.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/SmartCart-AI.git
cd SmartCart-AI
```

Create a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the Online Retail.xlsx dataset inside:

```text
data/raw/
```

## Run the Project

Run the complete machine learning pipeline:

```bash
python main.py
```

Launch the Streamlit dashboard:

```bash
streamlit run app.py
```

## Project Results

- Processed 392,692 transactions.
- Generated recommendations across 3,877 products.
- Analyzed 4,338 customers.
- Identified four customer segments using K-Means.

## Future Improvements

- Integrate real-time product recommendations.
- Evaluate recommendation quality using ranking metrics.
- Experiment with alternative recommendation algorithms.
- Deploy the application online.
- Add product popularity and business performance analytics.

## Author

Kuriti Mohan Krishna Vamsi

Machine Learning | Python | Data Science
