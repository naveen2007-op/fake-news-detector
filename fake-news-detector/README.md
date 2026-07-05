# 📰 Fake News Detector

A machine learning app that classifies news articles as REAL or FAKE based on their text.

**Live demo:** paste an article title + body, get an instant prediction.

## How it works

1. **Dataset:** ~6,300 labeled news articles (balanced REAL/FAKE), sourced from a
   well-known public dataset used in fake-news-classification research.
2. **Feature extraction — TF-IDF:** Converts each article's text into a vector of
   numbers representing how important each word is to that article (common words
   like "the" are downweighted; distinctive words are upweighted).
3. **Model — Linear classifier (Passive-Aggressive style, via `SGDClassifier`):**
   An online linear model well suited to high-dimensional sparse text data. It
   stays "passive" on correct predictions and updates aggressively on mistakes.
4. **Result:** 94.7% accuracy on a held-out 20% test set.

## Why this model choice?

TF-IDF + a linear classifier is a strong, fast, interpretable baseline for text
classification — it doesn't need a GPU or a pretrained language model, trains in
under a second on this dataset, and is easy to explain end-to-end (unlike a
black-box transformer).

## Limitations (important — read before demoing)

- Trained mostly on 2016-era US political news. It picks up **writing-style and
  vocabulary patterns** specific to that dataset — it does **not** verify facts
  or check sources.
- It will likely perform worse on news from other time periods, topics, or
  regions, since it hasn't seen that vocabulary during training.
- This is a portfolio/learning project demonstrating a text classification
  pipeline, not a production fact-checking tool.

## Tech stack

- Python, pandas, scikit-learn (TF-IDF + SGDClassifier)
- Streamlit (UI)

## Run it locally

```bash
pip install -r requirements.txt
python train.py      # trains the model, saves model.pkl + vectorizer.pkl
streamlit run app.py
```
