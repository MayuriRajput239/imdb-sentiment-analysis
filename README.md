# imdb-sentiment-analysis
End-to-end NLP project using IMDB reviews. TF-IDF, Logistic Regression and an interactive Gradio application.
# 🎬 Movie Review Sentiment Analyzer

A Streamlit web application that predicts whether a movie review has a **positive** or **negative** sentiment using a saved machine learning classifier and TF-IDF vectorizer.

## Demo

![Movie Review Sentiment Analyzer UI](Movie%20Review%20Sentiment%20Analyzer.png)

## Features

- **Interactive Web UI:** Clean Streamlit interface with a multi-line review input box and full-width **Analyze Sentiment** button[cite: 1, 2].
- **Text Preprocessing:** Strips HTML tags with BeautifulSoup, lowercases and trims text, and removes non-alphanumeric characters using regex.
- **Probability & Confidence Breakdown:** Displays the predicted sentiment banner along with side-by-side Positive and Negative probability metrics[cite: 1, 2].
- **Cached Artifacts:** Uses `@st.cache_resource` to load `model.joblib` and `tfidf.joblib` once per session.

## Project Structure

```text
.
├── app.py                              # Streamlit application
├── model.joblib                        # Trained scikit-learn classification model (with predict_proba)
├── tfidf.joblib                        # Fitted TF-IDF vectorizer
├── requirements.txt                    # Python dependencies
└── Movie Review Sentiment Analyzer.png # UI screenshot
