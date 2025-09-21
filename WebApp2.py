import streamlit as st
import pandas as pd
import joblib  # safer than pickle

# Load the trained model and vectorizer
model = joblib.load("C:\\Users\\Sherylle Rose\\Desktop\\Thesis_System\\random_forest_model.pkl")
vectorizer = joblib.load("C:\\Users\\Sherylle Rose\\Desktop\\Thesis_System\\vectorizer.pkl")

# Streamlit App
st.set_page_config(page_title="Sentiment Analysis", layout="wide")


col1, col2 = st.columns([1, 11])  # adjust proportions
with col1:
    st.image("C:\\Users\\Sherylle Rose\\Desktop\\Thesis_System\\ccitlogo.png", width=110)
with col2:
    st.title("Sentiment Analysis of Self-Assessed Student Competence in Programming Languages")

st.write("(Question)?")

comment = st.text_area("Enter your sentiments here:")

if st.button("Analyze Sentiment"):
    if comment.strip() == "":
        st.warning("Please enter some text first.")
    else:
        # Transform input
        comment_vector = vectorizer.transform([comment])
       
        # Predict
    sentiment = model.predict(comment_vector)[0]

# Map numeric output to label
    label_map = {0: "Weak Competence", 1: "Normal Competence", 2: "Strong Competence"}
    sentiment_label = label_map.get(sentiment, "Unknown")

    st.success(f"Sentiment Classification: {sentiment_label}")

