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
st.sidebar.title("⚙️ Settings")
show_confidence_bar = st.sidebar.checkbox("Show Confidence Bar", value=True)
show_raw_output = st.sidebar.checkbox("Show Raw Output (Debug)")

st.sidebar.markdown("---")
st.sidebar.info(
    "This application helps students verify online news "
    "and avoid misinformation."
)

# ---------------------------------------
# Load Fake News Model (cached)
# ---------------------------------------
@st.cache_resource
def load_model():
    try:
        hf_token = st.secrets.get("HUGGINGFACE_TOKEN", None)
        model_name = "hamzab/roberta-fake-news-classification"

        classifier = pipeline(
            "text-classification",
            model=model_name,
            token=hf_token,
            device=0 if torch.cuda.is_available() else -1
        )
        return classifier, None
    except Exception as e:
        return None, str(e)

# ---------------------------------------
# Main UI
# ---------------------------------------
st.title("📰 Fake News Detector for Students")
st.write(
    "Analyze online news articles using **AI & NLP** to detect "
    "fake or misleading information."
)

# Load model
with st.spinner("Loading AI model..."):
    classifier, error = load_model()

if error:
    st.error(f"Model Loading Error: {error}")
    st.stop()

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
# Prediction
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
        confidence = result["score"]

        # ✅ Robust label normalization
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
        # Results
        # ---------------------------------------
        st.subheader("📊 Analysis Result")

        if final_label == "FAKE":
            st.error("❌ This news appears to be **FAKE**")
        else:
            st.success("✅ This news appears to be **REAL**")

        st.write(f"**Confidence Score:** `{confidence:.2f}`")

        if show_confidence_bar:
            st.progress(confidence)

        if show_raw_output:
            st.subheader("🛠 Raw Model Output")
            st.json(result)

        st.info(
            "⚠️ This tool provides AI-based predictions and should be "
            "used only as an assistance tool."
        )

# ---------------------------------------
# Footer
# ---------------------------------------
st.markdown("---")
st.caption("Developed for Academic & Educational Use 🎓")
