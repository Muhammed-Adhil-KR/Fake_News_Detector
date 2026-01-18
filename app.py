import streamlit as st
import torch
from transformers import pipeline

# ---------------------------------------
# Page Configuration
# ---------------------------------------
st.set_page_config(
    page_title="Fake News Detector for Students",
    layout="centered"
)

# ---------------------------------------
# Sidebar
# ---------------------------------------
st.sidebar.title("⚙️ Application Settings")

enable_summary = st.sidebar.checkbox(
    "Enable AI Summarization (Long Text Only)",
    value=True
)

st.sidebar.markdown("---")
st.sidebar.info(
    "This AI-powered system helps students "
    "identify fake news and avoid misinformation."
)

st.sidebar.warning(
    "⚠️ AI predictions may not be 100% accurate. "
    "Always verify critical information."
)

# ---------------------------------------
# Load Fake News Model
# ---------------------------------------
@st.cache_resource
def load_fake_news_model():
    hf_token = st.secrets.get("HUGGINGFACE_TOKEN", None)
    model_name = "hamzab/roberta-fake-news-classification"

    classifier = pipeline(
        "text-classification",
        model=model_name,
        token=hf_token,
        device=0 if torch.cuda.is_available() else -1
    )
    return classifier

# ---------------------------------------
# Load Summarization Model
# ---------------------------------------
@st.cache_resource
def load_summarizer():
    return pipeline(
        "summarization",
        model="facebook/bart-large-cnn",
        device=0 if torch.cuda.is_available() else -1
    )

# ---------------------------------------
# Main UI
# ---------------------------------------
st.title("📰 Fake News Detector for Students")
st.write(
    "Analyze news articles using **Artificial Intelligence and NLP** "
    "to assess credibility and prevent the spread of misinformation."
)

# Load models
with st.spinner("Loading AI models..."):
    classifier = load_fake_news_model()
    summarizer = load_summarizer()

# ---------------------------------------
# Input
# ---------------------------------------
news_text = st.text_area(
    "Paste the News Article Text Here:",
    height=220,
    placeholder="Enter or paste news content..."
)

word_count = len(news_text.split())
st.caption(f"📝 Word Count: {word_count}")

# ---------------------------------------
# Analyze
# ---------------------------------------
if st.button("🔍 Analyze News"):
    if not news_text.strip():
        st.warning("Please enter some text.")
    else:
        if word_count > 600:
            st.warning("Long article detected. Text truncated for analysis.")
            news_text = news_text[:1500]

        with st.spinner("Analyzing content..."):
            result = classifier(news_text)[0]

        raw_label = result["label"].upper()
        confidence = float(result["score"])

        # ---------------------------------------
        # Label Normalization
        # ---------------------------------------
        LABEL_MAP = {
            "FAKE": "FAKE",
            "FALSE": "FAKE",
            "LABEL_0": "FAKE",
            "REAL": "REAL",
            "TRUE": "REAL",
            "LABEL_1": "REAL"
        }

        final_label = LABEL_MAP.get(raw_label, "REAL")

        # ---------------------------------------
        # Credibility Assessment
        # ---------------------------------------
        if confidence >= 0.85:
            credibility = "High"
        elif confidence >= 0.65:
            credibility = "Medium"
        else:
            credibility = "Low"

        # ---------------------------------------
        # Results
        # ---------------------------------------
        st.subheader("📊 Analysis Result")

        if final_label == "FAKE":
            st.error("❌ This news appears to be **FAKE**")
            st.warning("🚨 Do NOT share this content. It may cause misinformation.")
        else:
            st.success("✅ This news appears to be **REAL**")

        st.write(f"**Confidence Score:** `{confidence:.2f}`")
        st.write(f"**Credibility Level:** `{credibility}`")

        st.progress(confidence)

        # ---------------------------------------
        # Explainable AI
        # ---------------------------------------
        st.subheader("🔍 Why this prediction?")
        st.write(
            "The AI model evaluates linguistic patterns, tone, and semantic "
            "consistency commonly found in real and fake news articles."
        )

        # ---------------------------------------
        # AI Summarization
        # ---------------------------------------
        if enable_summary:
            st.subheader("🧠 AI-Generated Summary")

            if word_count > 15:
                with st.spinner("Generating summary..."):
                    summary = summarizer(
                        news_text,
                        max_length=120,
                        min_length=40,
                        do_sample=False
                    )[0]["summary_text"]

                if final_label == "FAKE":
                    st.warning(
                        "⚠️ This summary is generated from content classified as FAKE "
                        "and is provided only for awareness."
                    )

                st.write(summary)
            else:
                st.info("Text is too short for summarization.")

        # ---------------------------------------
        # Educational Note
        # ---------------------------------------
        st.info(
            "⚠️ This system is intended for educational purposes only. "
            "Always cross-check information from trusted sources."
        )

# ---------------------------------------
# Footer
# ---------------------------------------
st.markdown("---")
st.caption("Developed for Academic & Educational Use 🎓")
