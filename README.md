# 📰 Fake News Detector for Students

An AI-powered web application that helps students identify fake news using
Natural Language Processing (NLP) and Machine Learning.  
The system analyzes news articles and classifies them as **Real** or **Fake**
to promote responsible digital literacy.

---

## 🚀 Features

- Fake News Detection using Transformer-based NLP model
- Confidence score visualization
- User-friendly Streamlit web interface
- Lightweight and fast execution
- Designed for academic and educational use

---

## 🛠️ Technology Stack

- **Frontend:** Streamlit
- **Backend / AI:** Hugging Face Transformers
- **Language:** Python
- **Model:** RoBERTa Fake News Classification
- **Version Control:** Git & GitHub

---

## 📂 Project Structure

Fake_News_Detector/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/
│ └── secrets.toml # (not uploaded to GitHub)
└── venv/ # (ignored)


---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/Fake_News_Detector.git
cd Fake_News_Detector

2️⃣ Create Virtual Environment
python -m venv venv
venv\Scripts\activate

3️⃣ Install Dependencies
pip install -r requirements.txt

---

### Hugging Face API Configuration

Create the file:
.streamlit/secrets.toml


Add your Hugging Face token:
HUGGINGFACE_TOKEN = "your_huggingface_token_here"


▶️ Run the Application
streamlit run app.py