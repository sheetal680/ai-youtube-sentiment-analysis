import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import os

# ---------------------------
# Page Config
# ---------------------------
st.set_page_config(
    page_title="AI Sentiment Analysis Tool",
    layout="centered"
)

# ---------------------------
# Load Model (Cached)
# ---------------------------
@st.cache_resource
def load_model():
    model = joblib.load("model/sentiment_model.pkl")
    vectorizer = joblib.load("model/vectorizer.pkl")
    return model, vectorizer

if not os.path.exists("model/sentiment_model.pkl"):
    st.error("Model files not found. Train the model first.")
    st.stop()

model, vectorizer = load_model()

# ---------------------------
# Header
# ---------------------------
st.title("AI Sentiment Analysis Tool for YouTube & Social Media")
st.caption("Analyze audience sentiment to understand brand perception and engagement")

st.divider()

# ---------------------------
# Input Method
# ---------------------------
input_type = st.radio(
    "Select input method:",
    ["Upload CSV", "Paste Comments"],
    horizontal=True
)

comments = []

# ---------------------------
# CSV Upload
# ---------------------------
if input_type == "Upload CSV":
    uploaded_file = st.file_uploader(
        "Upload CSV file (must contain a 'comment' column)",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "comment" not in df.columns:
            st.error("CSV must contain a 'comment' column.")
            st.stop()

        st.subheader("📄 Uploaded Data Preview")
        st.dataframe(df.head(), use_container_width=True)

        comments = df["comment"].astype(str).tolist()

# ---------------------------
# Text Input
# ---------------------------
else:
    text_input = st.text_area(
        "Paste comments (one per line)",
        height=200,
        placeholder="Great editing\nWaste of time\nIt was okay"
    )

    if text_input.strip():
        comments = [c.strip() for c in text_input.split("\n") if c.strip()]

# ---------------------------
# Analyze
# ---------------------------
if st.button("Analyze Sentiment", type="primary"):
    if not comments:
        st.warning("Please provide comments to analyze.")
        st.stop()

    clean_comments = [c.lower() for c in comments]

    X_vec = vectorizer.transform(clean_comments)
    predictions = model.predict(X_vec)

    emoji_map = {
        "positive": "🟢 Positive",
        "neutral": "🟡 Neutral",
        "negative": "🔴 Negative"
    }

    result_df = pd.DataFrame({
        "Comment": comments,
        "Sentiment": [emoji_map[p] for p in predictions]
    })

    # Results
    st.subheader("📌 Sentiment per Comment")
    st.dataframe(result_df, use_container_width=True)

    # Summary
    raw_counts = pd.Series(predictions).value_counts()
    sentiment_percent = (raw_counts / raw_counts.sum()) * 100

    st.subheader("📊 Overall Audience Sentiment")

    for s in ["positive", "neutral", "negative"]:
        if s in sentiment_percent:
            st.write(f"**{emoji_map[s]}**: {sentiment_percent[s]:.2f}%")

    # Charts
    st.subheader("📈 Visual Insights")

    fig1, ax1 = plt.subplots()
    ax1.pie(
        raw_counts,
        labels=raw_counts.index.str.capitalize(),
        autopct="%1.1f%%",
        startangle=90
    )
    ax1.axis("equal")
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    raw_counts.plot(kind="bar", ax=ax2)
    ax2.set_xlabel("Sentiment")
    ax2.set_ylabel("Comments")
    st.pyplot(fig2)

    # Download
    st.download_button(
        "⬇️ Download Results as CSV",
        result_df.to_csv(index=False),
        file_name="sentiment_results.csv",
        mime="text/csv"
    )

    st.success("Sentiment analysis completed successfully.")
