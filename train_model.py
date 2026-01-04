import pandas as pd
import joblib
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Paths
DATA_PATH = "data/sample_comments.csv"
MODEL_DIR = "model"

os.makedirs(MODEL_DIR, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

if not {"comment", "sentiment"}.issubset(df.columns):
    raise ValueError("CSV must contain 'comment' and 'sentiment' columns")

X = df["comment"].astype(str).str.lower()
y = df["sentiment"].astype(str).str.lower()

# Vectorizer
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_vec = vectorizer.fit_transform(X)

# Model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced"
)

model.fit(X_vec, y)

# Save
joblib.dump(model, f"{MODEL_DIR}/sentiment_model.pkl")
joblib.dump(vectorizer, f"{MODEL_DIR}/vectorizer.pkl")

print("✅ Training completed successfully.")
