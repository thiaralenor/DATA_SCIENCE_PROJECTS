import joblib
from pathlib import Path
from preprocessing import clean_text


# Find the project root
BASE_DIR = Path(__file__).resolve().parent.parent

# Model paths
vectorizer_path = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
model_path = BASE_DIR / "models" / "fake_news_model.pkl"


# Load saved objects
vectorizer = joblib.load(vectorizer_path)
model = joblib.load(model_path)


def predict_news(article):

    # Clean the article
    cleaned_article = clean_text(article)

    # Convert article into TF-IDF features
    article_vector = vectorizer.transform([cleaned_article])

    # Make prediction
    prediction = model.predict(article_vector)[0]

    probabilities = model.predict_proba(article_vector)[0]

    confidence = max(probabilities)

    return prediction, confidence


if __name__ == "__main__":

    article = input("\nEnter a news article:\n")

    prediction, confidence = predict_news(article)

    print("\nPrediction:", prediction)

    print("Confidence:", round(confidence * 100, 2), "%")