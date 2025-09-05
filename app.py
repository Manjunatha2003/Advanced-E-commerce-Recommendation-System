import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ----------------------------
# Load dataset
# ----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("ecommerce_products_10000.csv")
    # Add dummy price, rating if not present
    if "price" not in df.columns:
        np.random.seed(42)
        df["price"] = np.random.randint(500, 50000, size=len(df))  # INR
    if "rating" not in df.columns:
        df["rating"] = np.round(np.random.uniform(3.0, 5.0, size=len(df)), 1)
    return df

df = load_data()

# ----------------------------
# Recommendation Function
# ----------------------------
def recommend_products(product_name, method="BoW", top_n=5):
    # Choose vectorizer
    if method == "BoW":
        vectorizer = CountVectorizer(stop_words="english")
    elif method == "TF-IDF":
        vectorizer = TfidfVectorizer(stop_words="english")
    else:
        vectorizer = TfidfVectorizer(stop_words="english")  # fallback

    # Fit + transform product titles
    vectors = vectorizer.fit_transform(df["title"].astype(str))
    cosine_sim = cosine_similarity(vectors)

    # Find index of selected product
    idx = df[df["title"] == product_name].index[0]

    # Sort similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]
    product_indices = [i[0] for i in sim_scores]

    return df.iloc[product_indices]

# ----------------------------
# Streamlit UI
# ----------------------------
st.title(" Advanced E-commerce Recommendation System")

# Search box
search_query = st.text_input("Search for a product:", "")

if search_query:
    # Match products with query
    matches = df[df["title"].str.contains(search_query, case=False, na=False)]
    if not matches.empty:
        selected_product = st.selectbox("Select a product:", matches["title"].values)
        method = st.radio("Recommendation Method", ["BoW", "TF-IDF"])
        if st.button("Recommend"):
            recommendations = recommend_products(selected_product, method)
            st.subheader("Recommended Products:")
            for _, row in recommendations.iterrows():
                st.markdown(f"**{row['title']}**")
                st.write(f" Category: {row.get('category', 'N/A')}")
                st.write(f" Price: ₹{row['price']}")
                st.write(f" Rating: {row['rating']}")
                st.write("---")
    else:
        st.warning("No products found. Try another search.")
