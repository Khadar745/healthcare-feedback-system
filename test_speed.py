import pandas as pd
import time
import sqlite3
import sys

from models.sentiment_models import SentimentAnalyzer
from models.topic_model import TopicClassifier
from utils.data_handlers import DataHandler

def test():
    data_handler = DataHandler()
    sentiment_analyzer = SentimentAnalyzer()
    topic_classifier = TopicClassifier()
    
    csv_file = 'feedback_report_20260423_213125.csv'
    try:
        df = pd.read_csv(csv_file)
        if 'text' in df.columns:
            feedbacks = df['text'].tolist()
        else:
            feedbacks = df['feedback_text'].tolist()
    except Exception:
        df = pd.read_csv('data/sample_healthcare_feedback.csv')
        feedbacks = df['feedback_text'].tolist()
    
    print(f"Processing {len(feedbacks)} items...")
    start = time.time()
    batch_data = []
    for feedback in feedbacks:
        primary_sentiment, sentiment_score = sentiment_analyzer.textblob_sentiment(feedback)
        topic, _ = topic_classifier.predict_topic(feedback)
        batch_data.append((
            feedback, primary_sentiment, sentiment_score,
            topic, "General", "CSV Upload"
        ))
    print(f"Processed {len(feedbacks)} items in {time.time()-start:.2f}s")
    
    print("Saving batch to SQLite...")
    start = time.time()
    data_handler.save_feedbacks_batch(batch_data)
    print(f"Saved batch in {time.time()-start:.2f}s")
    
    print("Fetching from SQLite...")
    start = time.time()
    current_df = data_handler.get_all_feedback()
    print(f"Fetched {len(current_df)} rows in {time.time()-start:.2f}s")
    
    print("Generating WordCloud...")
    start = time.time()
    from wordcloud import WordCloud
    text_combined = " ".join(current_df['text'].tolist())
    wc = WordCloud(width=800, height=400, background_color='white', colormap='viridis').generate(text_combined)
    print(f"WordCloud generated in {time.time()-start:.2f}s")

if __name__ == '__main__':
    test()
