import streamlit as st
import joblib
import re
from bs4 import BeautifulSoup

# Set up page configuration
st.set_page_config(
    page_title="Movie Review Sentiment Analyzer",
    page_icon="🎬",
    layout="centered"
)

st.title("🎬 Movie Review Sentiment Analyzer")
st.write("Enter a movie review below to predict whether its sentiment is positive or negative.")

# Load the saved model and tf-idf vectorizer
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.joblib')
    tfidf = joblib.load('tfidf.joblib')
    return model, tfidf

try:
    model, tfidf = load_artifacts()
except Exception as e:
    st.error(f"Error loading model artifacts: {e}. Please ensure 'model.joblib' and 'tfidf.joblib' are in the same directory.")
    st.stop()

# Preprocessing function
def clean_text(text):
    text = BeautifulSoup(text, "html.parser").get_text(" ")
    text = text.lower().strip()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text

# Text input
user_review = st.text_area("Your Review:", height=150, placeholder="Type or paste your movie review here...")

if st.button("Analyze Sentiment", use_container_width=True):
    if user_review.strip() == "":
        st.warning("Please enter some text to analyze.")
    else:
        # Preprocess and transform
        cleaned = clean_text(user_review)
        vectorized = tfidf.transform([cleaned])
        
        # Predict probability
        probs = model.predict_proba(vectorized)[0]
        neg_prob, pos_prob = probs[0], probs[1]
        
        # Display results
        if pos_prob > neg_prob:
            st.success(f"### Positive Review (Confidence: {pos_prob:.2%})")
        else:
            st.error(f"### Negative Review (Confidence: {neg_prob:.2%})")
            
        # Confidence breakdown
        st.write("**Confidence Breakdown:**")
        col1, col2 = st.columns(2)
        col1.metric("Positive Probability", f"{pos_prob:.2%}")
        col2.metric("Negative Probability", f"{neg_prob:.2%}")
