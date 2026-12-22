import json
from pathlib import Path

import streamlit as st
import tensorflow as tf

folder = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        folder / "emotion_cnn.keras", compile=False
    )


labels = json.loads(
    (folder / "emotion_labels.json").read_text(encoding="utf-8")
)

st.title("Emotion Detection from English Text")
text = st.text_area("Enter an English sentence")

if st.button("Predict"):
    clean_text = " ".join(text.lower().split())

    if not clean_text:
        st.warning("Please enter a sentence.")
    else:
        model = load_model()
        scores = model(tf.constant([clean_text]), training=False).numpy()[0]
        st.success(f"Predicted emotion: {labels[int(scores.argmax())]}")