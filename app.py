import streamlit as st
import torch
import torch.nn.functional as F
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Sentiment Analysis App",
    page_icon="💬",
    layout="centered"
)

st.title("💬 Sentiment Analysis using DistilBERT")
st.write("Analyze text sentiment as **Positive**, **Neutral**, or **Negative**")

# -------------------------------
# Device
# -------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -------------------------------
# Load Model (cached)
# -------------------------------
@st.cache_resource
def load_model():
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-sentiment"  # OR "yourname/distilbert-sentiment"
    ).to(device)

    tokenizer = DistilBertTokenizerFast.from_pretrained(
        "distilbert-sentiment"
    )

    model.eval()
    return model, tokenizer

model, tokenizer = load_model()

# -------------------------------
# Label Map
# -------------------------------
label_map = {
    0: "Negative 😡",
    1: "Neutral 😐",
    2: "Positive 😊"
}

# -------------------------------
# Prediction Function
# -------------------------------
def predict_sentiment(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    probs = F.softmax(outputs.logits, dim=1)
    confidence, pred = torch.max(probs, dim=1)

    return label_map[pred.item()], confidence.item(), probs.squeeze().cpu().numpy()

# -------------------------------
# UI
# -------------------------------
user_text = st.text_area(
    "Enter text to analyze sentiment:",
    height=150,
    placeholder="Type your text here..."
)

if st.button("🔍 Analyze Sentiment"):
    if user_text.strip() == "":
        st.warning("Please enter some text.")
    else:
        sentiment, confidence, probs = predict_sentiment(user_text)

        st.subheader("📌 Result")
        st.success(f"**Sentiment:** {sentiment}")
        st.info(f"**Confidence:** {confidence:.2%}")

        st.subheader("📊 Class Probabilities")
        st.bar_chart({
            "Negative": probs[0],
            "Neutral": probs[1],
            "Positive": probs[2]
        })

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Built with ❤️ using DistilBERT & Streamlit")
