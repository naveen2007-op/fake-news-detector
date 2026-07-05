"""
Fake News Detector - Training Script
-------------------------------------
Approach: TF-IDF (text -> numbers) + PassiveAggressiveClassifier (fast linear classifier,
the standard approach for this exact dataset).

Steps:
1. Load data
2. Split into train/test
3. Convert text -> TF-IDF vectors
4. Train classifier
5. Evaluate
6. Save model + vectorizer to disk (so the Streamlit app can load them instantly)
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load data
df = pd.read_csv("data/fake_or_real_news.csv")

# We use title + text together — more signal for the model than text alone
df["content"] = df["title"] + " " + df["text"]
X = df["content"]
y = df["label"]

# 2. Train/test split (80/20), stratify to keep the REAL/FAKE ratio equal in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. TF-IDF: turns each article into a vector of word-importance scores.
#    - stop_words='english' drops common filler words (the, is, and...)
#    - max_df=0.7 drops words that appear in >70% of documents (too common to be useful)
tfidf = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

# 4. Train the classifier.
#    This is configured to behave as a Passive-Aggressive classifier: an online linear
#    model that stays "passive" (doesn't update) when it classifies correctly, and is
#    "aggressive" (updates hard) when wrong. Well suited to text classification, fast,
#    and a well-known baseline for this dataset. (sklearn now recommends this SGDClassifier
#    config over the older, deprecated PassiveAggressiveClassifier class.)
model = SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, max_iter=50)
model.fit(X_train_tfidf, y_train)

# 5. Evaluate
y_pred = model.predict(X_test_tfidf)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred, labels=["FAKE", "REAL"])

print(f"Accuracy: {acc*100:.2f}%\n")
print("Confusion Matrix (rows=actual, cols=predicted) [FAKE, REAL]:")
print(cm)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 6. Save model + vectorizer
joblib.dump(model, "model.pkl")
joblib.dump(tfidf, "vectorizer.pkl")
print("\nSaved model.pkl and vectorizer.pkl")
