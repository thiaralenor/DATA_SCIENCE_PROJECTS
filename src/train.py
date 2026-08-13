import joblib
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from preprocessing import clean_text

BASE_DIR = Path(__file__).resolve().parent.parent

FAKE_DATA_PATH = BASE_DIR / "data" / "raw" / "fake.csv"
TRUE_DATA_PATH = BASE_DIR / "data" / "raw" / "true.csv"

MODEL_DIR = BASE_DIR / "models"

# Load data
fake_df = pd.read_csv(FAKE_DATA_PATH)
true_df = pd.read_csv(TRUE_DATA_PATH)

#Add Lables
fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

# Combine Datasets
df = pd.concat([fake_df, true_df], ignore_index=True)

# Clean text
df["clean_text"] = df["text"].apply(clean_text)


# Features and target
X = df["clean_text"]
y = df["label"]

# Split dataJ
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train_tfidf, y_train)


# Evaluate
predictions = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)
print(classification_report(y_test, predictions))



# Save
joblib.dump(
    vectorizer,
    MODEL_DIR / "tfidf_vectorizer.pkl"
)

joblib.dump(
    model,
    MODEL_DIR / "fake_news_model.pkl"
)

print("\nModel and vectorizer saved successfully!")