# 🏥 AI-Powered Healthcare Feedback Intelligence System

## Overview
An advanced machine learning system for analyzing healthcare patient feedback in real-time using NLP, sentiment analysis, and machine learning models.

## Features
- ✅ **Multiple Data Input Methods**: CSV upload, API, live stream, manual input
- ✅ **Advanced Text Preprocessing**: Tokenization, lemmatization, stopword removal
- ✅ **5 Sentiment Analysis Models**: TextBlob, VADER, Logistic Regression, Naive Bayes, SVM
- ✅ **Topic Classification**: Automatically categorizes feedback into 5 healthcare topics
- ✅ **Comprehensive Evaluation**: Accuracy, precision, recall, F1 score, confusion matrices, ROC curves
- ✅ **Interactive Dashboard**: Real-time visualizations with Streamlit
- ✅ **Alert System**: Threshold-based alerts for negative feedback
- ✅ **Department Analytics**: Performance tracking by department
- ✅ **Report Generation**: Export to CSV, Excel, PDF formats

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone or Download
```bash
git clone https://github.com/yourusername/healthcare-feedback-system.git
cd healthcare-feedback-system
```

### Step 2: Set Up Virtual Environment (Recommended)
```bash
# Windows
python -m venv myenv
myenv\Scripts\activate

# macOS/Linux
python3 -m venv myenv
source myenv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
You can launch the system using the unified launcher which handles environment setup and NLTK data downloads:
```bash
python run.py
```

Alternatively, run the Streamlit app directly:
```bash
streamlit run app.py
```

## 🚀 Usage Guide
1. **Dashboard**: View real-time metrics and sentiment distributions.
2. **Data Input**:
   - **CSV Upload**: Upload batches of patient feedback (template provided in-app).
   - **Manual Input**: Type individual feedback entries directly.
   - **Live Stream**: Simulate a stream of incoming feedback.
   - **API**: Send POST requests to `http://localhost:5000/api/feedback`.
3. **Model Comparison**: Use the 'Model Comparison' tab to evaluate performance across different ML algorithms.
4. **Alerts**: Monitor the sidebar for negative sentiment threshold alerts.
5. **Reports**: Export your findings as CSV, Excel, or PDF.

## 📂 Project Structure
- `app.py`: Main Streamlit application and dashboard.
- `run.py`: Unified launcher and environment setup script.
- `models/`: Sentiment analysis and topic classification logic.
- `preprocessing/`: Text cleaning and NLP pipeline.
- `utils/`: Data handlers, alert system, and report generation.
- `data/`: Local storage for feedback and datasets.

## 🛠️ Tech Stack
- **Frontend**: Streamlit
- **ML/NLP**: Scikit-learn, NLTK, TextBlob, VADER
- **Data**: Pandas, NumPy
- **API**: Flask
- **Visuals**: Plotly, WordCloud

---
© 2024 Healthcare Feedback Intelligence System