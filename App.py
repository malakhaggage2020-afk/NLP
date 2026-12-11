"""
COVID-19 Tweet Sentiment Analysis - Streamlit app
Models: Simple RNN, BiLSTM (Keras) and DistilBERT (Hugging Face)
Run:  streamlit run app.py
"""
import re
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import nltk
import emoji
import contractions
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# ----------------------------------------------------------------------
# Page setup
# ----------------------------------------------------------------------
st.set_page_config(page_title="COVID-19 Tweet Sentiment", page_icon="🦠", layout="centered")

# ----------------------------------------------------------------------
# Paths (works with saved_models/ or saved_models/saved_models/)
# ----------------------------------------------------------------------
HERE = Path(__file__).parent
SAVED = HERE / "saved_models"
if not (SAVED / "rnn_model.keras").exists() and (SAVED / "saved_models" / "rnn_model.keras").exists():
    SAVED = SAVED / "saved_models"
# DistilBERT is hosted on Hugging Face (too large for GitHub)
HF_REPO = "Malak-gad24/bert-sentiment"
HF_SUBFOLDER = "bert_sentiment_model"

# Test-set results from the notebook (used in the "Model comparison" tab)
RESULTS = pd.DataFrame([
    {"Model": "Simple RNN",  "Accuracy": 0.7854, "Precision": 0.7906, "Recall": 0.7854, "F1-score": 0.7818},
    {"Model": "BiLSTM",      "Accuracy": 0.8349, "Precision": 0.8345, "Recall": 0.8349, "F1-score": 0.8346},
    {"Model": "DistilBERT",  "Accuracy": 0.9153, "Precision": 0.9154, "Recall": 0.9153, "F1-score": 0.9148},
])

EMOJI = {"Negative": "😠", "Neutral": "😐", "Positive": "😊"}


# ----------------------------------------------------------------------
# Preprocessing (IDENTICAL to the notebook - used for RNN / BiLSTM only)
# ----------------------------------------------------------------------
@st.cache_resource
def setup_nlp():
    for pkg in ["stopwords", "punkt", "punkt_tab", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    negation_words = {"not", "no", "nor", "never"}
    sw = set(stopwords.words("english")) - negation_words
    return sw, WordNetLemmatizer()


def preprocess_text(text: str) -> str:
    stop_words, lemmatizer = setup_nlp()
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = text.replace("#", " ")
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = word_tokenize(text)
    tokens = [w for w in tokens if w not in stop_words]
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return " ".join(tokens)


# ----------------------------------------------------------------------
# Loading (cached, so models load only once)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading tokenizer...")
def load_keras_shared():
    with open(SAVED / "keras_tokenizer.pkl", "rb") as f:
        tok = pickle.load(f)
    with open(SAVED / "sequence_config.json") as f:
        cfg = json.load(f)
    return tok, cfg


@st.cache_resource(show_spinner="Loading Simple RNN...")
def load_rnn():
    from tensorflow.keras.models import load_model
    return load_model(SAVED / "rnn_model.keras")


@st.cache_resource(show_spinner="Loading BiLSTM...")
def load_lstm():
    from tensorflow.keras.models import load_model
    return load_model(SAVED / "lstm_model.keras")


@st.cache_resource(show_spinner="Loading DistilBERT from Hugging Face (first time only)...")
def load_bert_assets():
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(HF_REPO, subfolder=HF_SUBFOLDER)
    model = AutoModelForSequenceClassification.from_pretrained(HF_REPO, subfolder=HF_SUBFOLDER)
    model.eval()
    return tok, model


@st.cache_resource
def load_label_encoder():
    with open(SAVED / "label_encoder.pkl", "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
def predict_keras(text: str, which: str) -> np.ndarray:
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    tok, cfg = load_keras_shared()
    model = load_rnn() if which == "Simple RNN" else load_lstm()
    seq = tok.texts_to_sequences([preprocess_text(text)])
    pad = pad_sequences(seq, maxlen=cfg["max_len"], padding="post", truncating="post")
    return model.predict(pad, verbose=0)[0]


def predict_bert(text: str) -> np.ndarray:
    import torch
    tok, model = load_bert_assets()
    # DistilBERT was trained on the ORIGINAL text (no cleaning)
    enc = tok(text, truncation=True, padding="max_length", max_length=128, return_tensors="pt")
    with torch.no_grad():
        logits = model(**enc).logits
    return torch.softmax(logits, dim=1).numpy()[0]


def predict(text: str, model_name: str) -> np.ndarray:
    if model_name == "DistilBERT":
        return predict_bert(text)
    return predict_keras(text, model_name)


def show_result(model_name: str, probs: np.ndarray, classes):
    idx = int(np.argmax(probs))
    label = classes[idx]
    st.markdown(f"### {model_name}")
    c1, c2 = st.columns(2)
    c1.metric("Prediction", f"{EMOJI.get(label, '')} {label}")
    c2.metric("Confidence", f"{probs[idx] * 100:.1f}%")
    st.bar_chart(pd.DataFrame({"Probability": probs}, index=list(classes)))


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------
st.title("🦠 COVID-19 Tweet Sentiment Analysis")
st.caption("Classify a tweet as Negative, Neutral or Positive using RNN, BiLSTM or DistilBERT.")

if not SAVED.exists():
    st.error(f"Could not find the saved_models folder next to app.py: {SAVED}")
    st.stop()

le = load_label_encoder()
classes = list(le.classes_)

tab_predict, tab_compare = st.tabs(["Predict", "Model comparison"])

with tab_predict:
    choice = st.selectbox("Choose a model", ["DistilBERT", "BiLSTM", "Simple RNN", "Compare all models"])
    text = st.text_area("Enter a tweet", height=130,
                        placeholder="e.g. I don't like this situation at all")

    if st.button("Analyze sentiment", type="primary"):
        if not text.strip():
            st.warning("Please enter some text first.")
        else:
            with st.spinner("Predicting..."):
                names = ["Simple RNN", "BiLSTM", "DistilBERT"] if choice == "Compare all models" else [choice]
                outputs = {}
                for name in names:
                    try:
                        outputs[name] = predict(text, name)
                    except Exception as e:
                        st.error(f"{name} failed: {e}")
            if choice == "Compare all models" and outputs:
                table = pd.DataFrame({
                    n: {c: f"{p * 100:.1f}%" for c, p in zip(classes, probs)}
                    for n, probs in outputs.items()
                }).T
                table.insert(0, "Prediction", [classes[int(np.argmax(p))] for p in outputs.values()])
                st.dataframe(table, use_container_width=True)
            else:
                for name, probs in outputs.items():
                    show_result(name, probs, classes)

            if choice != "DistilBERT" and outputs:
                with st.expander("Cleaned text sent to RNN / BiLSTM"):
                    st.code(preprocess_text(text) or "(empty after cleaning)")

with tab_compare:
    st.subheader("Test-set performance (weighted averages)")
    st.dataframe(RESULTS.style.format({c: "{:.4f}" for c in RESULTS.columns[1:]}),
                 use_container_width=True, hide_index=True)
    st.bar_chart(RESULTS.set_index("Model")[["Accuracy", "F1-score"]])
    st.markdown(
        "- **Simple RNN** is a baseline and overfits quickly.\n"
        "- **BiLSTM** keeps context in both directions and handles negation better.\n"
        "- **DistilBERT** is pretrained on large text, so it reaches the best results, "
        "especially on the Neutral class."
    )
