# 📰 TruthLens — Fake News Detector

TruthLens is a machine-learning-based Fake News Detection MVP. It allows a user to paste a news article and receive a prediction of:

- REAL
- FAKE

The system uses Natural Language Processing (NLP), TF-IDF vectorization, and Logistic Regression.

> **Important:** TruthLens is a machine-learning classification system, not a complete fact-checking system. A `REAL` prediction means that the model classified the article as REAL based on patterns learned from its training data. It does not independently verify every factual claim in an article.

---

## 1. Project Objective

The objective of TruthLens is to demonstrate how machine learning can be applied to text classification and fake-news detection.

The project follows this workflow:

Raw News Data
↓
Data Cleaning
↓
Labeling
↓
Train/Test Split
↓
TF-IDF Vectorization
↓
Logistic Regression
↓
Model Evaluation
↓
Save Model and Vectorizer
↓
Streamlit Application
↓
User Enters Article
↓
REAL / FAKE Prediction


---

## 2. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF
- Logistic Regression
- Joblib
- Jupyter Notebook
- Streamlit
- VS Code


---

## 3. Project Structure

fake-news-detector/
│
├── data/
│   ├── raw/
│   │   ├── fake.csv
│   │   └── true.csv
│   │
│   └── processed/
│
├── notebooks/
│   └── fake_news_model.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   ├── tfidf_vectorizer.pkl
│   └── fake_news_model.pkl
│
├── app/
│   └── app.py
│
├── requirements.txt
│
└── README.md


### Folder descriptions

### `data/raw/`

Contains the original datasets:

- `fake.csv`
- `true.csv`

The raw datasets are kept unchanged.

### `data/processed/`

This folder is reserved for cleaned or transformed datasets.

It may remain empty if processed data is not being saved to a file.

### `notebooks/`

Contains the Jupyter Notebook used for:

- Exploring the dataset
- Cleaning data
- Experimenting with the model
- Testing different approaches
- Evaluating the model

### `src/`

Contains the main Python source code.

`preprocessing.py`
- Contains the text-cleaning function.

`train.py`
- Loads the datasets.
- Labels the data.
- Cleans the text.
- Splits the data.
- Creates TF-IDF features.
- Trains the Logistic Regression model.
- Evaluates the model.
- Saves the model and vectorizer.

`predict.py`
- Loads the saved model.
- Loads the saved TF-IDF vectorizer.
- Cleans new articles.
- Converts them into TF-IDF features.
- Predicts REAL or FAKE.

### `models/`

Contains the trained machine-learning files:

- `tfidf_vectorizer.pkl`
- `fake_news_model.pkl`

### `app/`

Contains the Streamlit user interface.

### `requirements.txt`

Contains the Python packages required to run the project.


---

# 4. Dataset

The project uses two CSV datasets:

```text
fake.csv
true.csv

The datasets are loaded separately:

fake_df = pd.read_csv("../data/raw/fake.csv")
true_df = pd.read_csv("../data/raw/true.csv")

Labels are then assigned:
fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

The datasets are combined:

df = pd.concat(
    [fake_df, true_df],
    ignore_index=True
)

The final dataset therefore contains two classes:

FAKE
REAL

During development, the class distribution was:
FAKE    23481
REAL    21417

This means the dataset contains more FAKE articles than REAL articles.

This class imbalance should be considered when evaluating the model.

5. Text Preprocessing

Before training the machine-learning model, the news articles are cleaned.

The cleaning function is:

import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()

The function performs the following operations:

Converts text to lowercase.
Removes URLs.
Removes special characters and numbers.
Removes unnecessary whitespace.
Returns the cleaned text.

The function is applied to the dataset using:

df["clean_text"] = df["text"].apply(clean_text)
6. TF-IDF

TF-IDF means:

Term Frequency-Inverse Document Frequency

TF-IDF converts text into numerical features that can be processed by a machine-learning model.

The project uses:

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

The vectorizer is fitted only on the training data:

X_train_tfidf = vectorizer.fit_transform(X_train)

The test data is transformed using the same vectorizer:

X_test_tfidf = vectorizer.transform(X_test)

This prevents information from the test set from leaking into the training process.

7. Machine Learning Model

The project uses Logistic Regression for classification.

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000
)

model.fit(
    X_train_tfidf,
    y_train
)

Logistic Regression was selected because it is:

Simple
Fast
Effective for many text-classification problems
Easy to implement
Suitable for an MVP
8. Train/Test Split

The dataset is divided into training and testing data using:

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
test_size=0.2

20% of the data is used for testing.

random_state=42

Ensures that the same split can be reproduced.

stratify=y

Maintains a similar proportion of FAKE and REAL articles in both training and testing sets.

9. Model Evaluation

The trained model achieved approximately:

Accuracy: 0.9900890868596882

This is approximately:

99.01%

The classification report was:

              precision    recall  f1-score   support

        FAKE       0.99      0.99      0.99      4696
        REAL       0.99      0.99      0.99      4284

    accuracy                           0.99      8980
   macro avg       0.99      0.99      0.99      8980
weighted avg       0.99      0.99      0.99      8980

The model therefore performed very well on the current test set.

However, this does not mean that the model will correctly classify 99% of every news article on the internet.

The test dataset is derived from the same overall data distribution as the training dataset. Completely new articles may have different topics, sources, vocabulary, writing styles, and claims.

External validation is therefore an important future improvement.

10. Saving the Model

After training, the TF-IDF vectorizer and Logistic Regression model are saved using Joblib.

import joblib

joblib.dump(
    vectorizer,
    "models/tfidf_vectorizer.pkl"
)

joblib.dump(
    model,
    "models/fake_news_model.pkl"
)

The saved files are:

models/
├── tfidf_vectorizer.pkl
└── fake_news_model.pkl

Both are required when making predictions on new articles.

11. Prediction System

The prediction pipeline works as follows:

New Article
     ↓
Text Cleaning
     ↓
Saved TF-IDF Vectorizer
     ↓
TF-IDF Features
     ↓
Saved Logistic Regression Model
     ↓
Prediction
     ↓
REAL / FAKE

The prediction function returns:

return prediction, confidence

The prediction is either:

REAL

or:

FAKE

The confidence value represents the model's predicted probability for its chosen class.

It should not be interpreted as a guarantee that the article is factually true or false.

12. Streamlit Application

TruthLens includes a Streamlit web interface.

The user can:

Open the application.
Paste a news article.
Click "Analyze Article".
Receive a REAL or FAKE prediction.

Example output:

Prediction

REAL

Confidence
94.7%

or:

Prediction

FAKE

Confidence
97.2%

The application uses a dark-purple visual design with lavender, pink, and purple accents.

13. Setting Up the Project
Step 1 — Open the Project

Open the project folder in VS Code.

Example:

D:\DATA_SCIENCE INTERNSHIP\fake-news-detector
Step 2 — Activate the Virtual Environment

The virtual environment used during development is located in the general parent directory:

D:\DATA_SCIENCE INTERNSHIP\.venv313

Open PowerShell and run:

cd "D:\DATA_SCIENCE INTERNSHIP"

Activate the environment:

.\.venv313\Scripts\Activate.ps1

You should see:

(.venv313)

at the beginning of your terminal prompt.

Then move into the project:

cd fake-news-detector
14. Installing Dependencies

With the virtual environment activated, run:

pip install -r requirements.txt

You can verify that Joblib is installed:

python -c "import joblib; print(joblib.__version__)"

You can verify Scikit-learn:

python -c "import sklearn; print(sklearn.__version__)"
15. Training the Model

From the project root, run:

python src/train.py

A successful training process should display model evaluation information such as:

Accuracy: 0.99

and:

Model and vectorizer saved successfully!

The trained files should then appear in:

models/
16. Testing the Prediction Script

Run:

python src/predict.py

The program asks:

Enter a news article:

Paste an article and press Enter.

The output will be similar to:

Prediction: REAL
Confidence: 94.7 %

or:

Prediction: FAKE
Confidence: 97.2 %
17. Running the Streamlit Application

From the project root, run:

streamlit run app/app.py

Streamlit will provide a local address that can be opened in a browser.

18. Development Errors and Solutions

The following errors occurred during development.

Error 1 — Running predict.py from the wrong directory
Error
python src/predict.py

can't open file:
D:\DATA_SCIENCE INTERNSHIP\fake-news-detector\src\src\predict.py
Cause

The terminal was already inside the src folder.

Running:

python src/predict.py

from inside src caused Python to search for:

src/src/predict.py
Solution

From the project root:

python src/predict.py

Or, if already inside src:

python predict.py
Error 2 — ModuleNotFoundError: No module named 'joblib'
Error
ModuleNotFoundError: No module named 'joblib'
Cause

Joblib was not installed in the active virtual environment.

Solution

Run:

pip install joblib

The installation was verified with:

python -c "import joblib; print(joblib.__version__)"

The installed version during development was:

1.5.3
Error 3 — ModuleNotFoundError: No module named 'sklearn'
Error
ModuleNotFoundError: No module named 'sklearn'
Cause

Scikit-learn was not installed in the active virtual environment.

The saved model and TF-IDF vectorizer depend on Scikit-learn when loaded.

Solution

Run:

pip install scikit-learn
Error 4 — FileNotFoundError for Fake.csv
Error
FileNotFoundError:
No such file or directory:
'../data/raw/Fake.csv'
Cause

The actual dataset files were:

fake.csv
true.csv

The Python code used:

Fake.csv
True.csv

The filenames did not match.

Solution

Use:

fake_df = pd.read_csv("../data/raw/fake.csv")
true_df = pd.read_csv("../data/raw/true.csv")

The project now consistently uses:

fake.csv
true.csv
Error 5 — Incorrect DATA_PATH

Two paths were initially assigned to the same variable:

DATA_PATH = BASE_DIR / "data" / "raw" / "Fake.csv"
DATA_PATH = BASE_DIR / "data" / "raw" / "True.csv"
Problem

The second assignment overwrites the first.

Solution

Use separate variables:

FAKE_DATA_PATH = BASE_DIR / "data" / "raw" / "fake.csv"

TRUE_DATA_PATH = BASE_DIR / "data" / "raw" / "true.csv"

Then:

fake_df = pd.read_csv(FAKE_DATA_PATH)
true_df = pd.read_csv(TRUE_DATA_PATH)
Error 6 — NameError: name 'df' is not defined
Error
NameError: name 'df' is not defined

The code attempted:

df["clean_text"] = df["text"].apply(clean_text)
Cause

df had not yet been created.

The two datasets existed as:

fake_df
true_df

but had not been combined.

Solution

First assign labels:

fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

Then combine:

df = pd.concat(
    [fake_df, true_df],
    ignore_index=True
)

Then clean the text:

df["clean_text"] = df["text"].apply(clean_text)
Error 7 — Conflicting label systems

Initially, the notebook used:

fake_df["label"] = 0
true_df["label"] = 1

Later, it used:

fake_df["label"] = "FAKE"
true_df["label"] = "REAL"
Problem

Using different label systems during different stages can create confusion.

Solution

The project standardized on:

fake_df["label"] = "FAKE"
true_df["label"] = "REAL"

This allows the model and application to directly work with:

FAKE
REAL
Error 8 — NameError: name 'model' is not defined
Error
NameError: name 'model' is not defined

The code attempted:

predictions = model.predict(X_test_tfidf)
Cause

The Logistic Regression model had not been created and trained before predictions were requested.

Solution

Create and train the model first:

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

model.fit(
    X_train_tfidf,
    y_train
)

Then:

predictions = model.predict(X_test_tfidf)
Error 9 — Incorrect prediction unpacking

The prediction function returns two values:

return prediction, confidence

The UI initially attempted:

prediction = predict_news(article)
Problem

The function returns:

prediction
confidence

not just one value.

Solution

Use:

prediction, confidence = predict_news(article)
19. Model Generalization Problem

During development, the model sometimes predicted manually written REAL examples as FAKE.

This is an important machine-learning issue.

The model achieved approximately 99% accuracy on the test set, but this does not guarantee the same performance on completely new articles.

The model learns patterns from its training data, including:

Vocabulary
Writing style
Topics
Sources
Word combinations
Other patterns associated with the labels

A manually written article or an article from a completely different source may have patterns that are different from the training data.

Therefore, the model may sometimes make incorrect predictions.

20. Why 99% Accuracy Does Not Mean Perfect Fake-News Detection

A high test accuracy does not mean that the model actually understands whether a statement is factually true.

For example, the model may learn:

Certain words + certain writing style
                ↓
              FAKE

rather than:

Is the claim actually supported by evidence?

This is one of the limitations of a TF-IDF text-classification approach.

TruthLens should therefore be considered a news classification model, rather than a complete fact-checking system.

21. Future Improvements

Several improvements can make TruthLens more reliable.

21.1 Use More Diverse Datasets

Add datasets containing:

Different news sources
Different topics
Different writing styles
Different time periods
Different types of misinformation

This can improve generalization.

21.2 External Validation

Test the trained model using an entirely separate dataset that was not used during training or testing.

This gives a better estimate of real-world performance.

21.3 Improve Dataset Balance

The current dataset contains more FAKE than REAL articles.

Future versions can investigate balanced datasets and appropriate evaluation metrics.

21.4 Try Other Machine-Learning Algorithms

Potential alternatives include:

Naive Bayes
Linear SVM
Random Forest
Gradient Boosting
Other text-classification algorithms

These can be compared against Logistic Regression.

21.5 Improve NLP

Future versions could experiment with:

N-grams
Lemmatization
Stemming
Named Entity Recognition
Word embeddings
Transformer models
21.6 Add Fact Verification

A more advanced version could use external evidence to determine whether claims in an article are supported or contradicted.

The future architecture could be:

Article
   ↓
Claim Extraction
   ↓
Evidence Retrieval
   ↓
Evidence Analysis
   ↓
Supported / Contradicted / Unclear

This would move the project beyond simple text classification toward a more complete fact-checking system.

21.7 Improve the User Interface

Future versions could include:

Article history
Confidence visualization
Model explanation
Source analysis
Evidence links
Claim-by-claim analysis
Improved mobile responsiveness
22. Limitations

The current version has several limitations:

It depends heavily on the quality and diversity of the training dataset.
It may perform poorly on articles with writing styles different from the training data.
It does not independently verify claims.
Model confidence is not the same as factual certainty.
Dataset bias may affect predictions.
A high test-set accuracy may not represent real-world accuracy.
New types of misinformation may not be recognized correctly.
23. Current MVP Features

The current version supports:

Loading FAKE and REAL news datasets
Text preprocessing
TF-IDF feature extraction
Logistic Regression classification
Train/test evaluation
Model saving with Joblib
Loading saved models
Prediction of new articles
Confidence scores
Streamlit web interface
REAL/FAKE output
Dark-purple modern UI
24. Example

A user enters:

[News article pasted here]

The system processes it:

Article
   ↓
Cleaning
   ↓
TF-IDF
   ↓
Logistic Regression
   ↓
Prediction

The application may return:

Prediction

REAL

Confidence
94.7%

or:

Prediction

FAKE

Confidence
97.2%
25. Conclusion

TruthLens demonstrates a complete beginner-to-intermediate machine-learning workflow for text classification.

The project combines:

Python
+
Pandas
+
NLP
+
TF-IDF
+
Logistic Regression
+
Joblib
+
Streamlit

The current model provides a strong baseline on the available test data, achieving approximately 99% accuracy.

However, real-world fake-news detection is more difficult than classifying articles from a fixed dataset. Future versions should focus on improving dataset diversity, external validation, model generalization, and evidence-based fact verification.

TruthLens is therefore a starting point for developing a more advanced AI-assisted news verification system.


Stremlit links:   Local URL: http://localhost:8503
  Network URL: http://192.168.1.187:8503