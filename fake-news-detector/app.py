import streamlit as st
import joblib

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

# Load the trained model + vectorizer (saved by train.py)
@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

model, vectorizer = load_model()

st.title("📰 Fake News Detector")
st.write(
    "Paste a news article's title + body below. The model was trained on ~6,300 "
    "labeled real/fake articles using TF-IDF + a linear classifier, and scores "
    "94.7% accuracy on held-out test data."
)

title = st.text_input("Article Title (optional)")
text = st.text_area("Article Text", height=250, placeholder="Paste the article body here...")

if st.button("Check Article", type="primary"):
    content = f"{title} {text}".strip()
    if len(content) < 20:
        st.warning("Please paste a longer piece of text for an accurate prediction.")
    else:
        vec = vectorizer.transform([content])
        prediction = model.predict(vec)[0]
        # decision_function gives distance from the separating boundary — a rough
        # proxy for confidence (not a true probability, since this model type doesn't
        # output probabilities directly)
        confidence = abs(model.decision_function(vec)[0])

        if prediction == "FAKE":
            st.error(f"🚩 Predicted: **FAKE NEWS**")
        else:
            st.success(f"✅ Predicted: **REAL NEWS**")

        st.caption(f"Confidence score: {confidence:.2f} (higher = more confident)")

st.divider()
st.caption(
    "⚠️ This is a portfolio ML project, not a fact-checking tool. It detects writing-style "
    "patterns learned from a specific dataset (mostly 2016 US political news) — it does not "
    "verify facts, and should not be used to judge real-world news."
)
