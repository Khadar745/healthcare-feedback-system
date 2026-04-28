import pandas as pd
import sqlite3
from datetime import datetime
import json
from flask import Flask, request, jsonify
from flask_cors import CORS
import threading
import time
import random

class DataHandler:
    def __init__(self, db_path='data/healthcare_feedback.db'):
        self.db_path = db_path
        self.init_database()
        
    def init_database(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                sentiment TEXT,
                sentiment_score REAL,
                topic TEXT,
                department TEXT,
                source TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        
    def save_feedback(self, text, sentiment, sentiment_score, topic, department, source):
        """Save feedback to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO feedback (text, sentiment, sentiment_score, topic, department, source, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (text, sentiment, sentiment_score, topic, department, source, datetime.now()))
        
        conn.commit()
        conn.close()
        
    def save_feedbacks_batch(self, feedbacks_data):
        """Save multiple feedbacks to database efficiently"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        now = datetime.now()
        data_with_timestamp = [
            (text, sentiment, sentiment_score, topic, department, source, now)
            for text, sentiment, sentiment_score, topic, department, source in feedbacks_data
        ]
        
        cursor.executemany('''
            INSERT INTO feedback (text, sentiment, sentiment_score, topic, department, source, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', data_with_timestamp)
        
        conn.commit()
        conn.close()
        
    def load_from_csv(self, file_path):
        """Load feedback from CSV file"""
        try:
            df = pd.read_csv(file_path)
            required_columns = ['feedback_text']
            
            if 'feedback_text' not in df.columns:
                raise ValueError("CSV must contain 'feedback_text' column")
                
            return df['feedback_text'].tolist()
        except Exception as e:
            print(f"Error loading CSV in DataHandler: {e}")
            raise e
        
    def get_all_feedback(self, limit=1000):
        """Retrieve all feedback from database"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(f"SELECT * FROM feedback ORDER BY timestamp DESC LIMIT {limit}", conn)
        conn.close()
        return df
        
    def get_department_scores(self):
        """Calculate average sentiment scores by department"""
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("""
            SELECT department, 
                   AVG(sentiment_score) as avg_score,
                   COUNT(*) as total_feedback,
                   SUM(CASE WHEN sentiment = 'Negative' THEN 1 ELSE 0 END) as negative_count
            FROM feedback 
            GROUP BY department
        """, conn)
        conn.close()
        return df

    def clear_database(self):
        """Delete all feedback records from the database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('DELETE FROM feedback')
        conn.commit()
        conn.close()

class APIHandler:
    def __init__(self, data_handler, sentiment_analyzer, topic_classifier):
        self.app = Flask(__name__)
        CORS(self.app)
        self.data_handler = data_handler
        self.sentiment_analyzer = sentiment_analyzer
        self.topic_classifier = topic_classifier
        self.setup_routes()
        
    def setup_routes(self):
        @self.app.route('/api/feedback', methods=['POST'])
        def receive_feedback():
            data = request.json
            text = data.get('text', '')
            
            # Analyze sentiment
            primary_sentiment, sentiment_score = self.sentiment_analyzer.textblob_sentiment(text)
            
            # Predict topic
            topic, topic_conf = self.topic_classifier.predict_topic(text)
            
            # Save to database
            self.data_handler.save_feedback(
                text, primary_sentiment, sentiment_score, 
                topic, data.get('department', 'General'), 'API'
            )
            
            return jsonify({
                'status': 'success',
                'sentiment': primary_sentiment,
                'sentiment_score': sentiment_score,
                'topic': topic,
                'topic_confidence': topic_conf
            })
            
        @self.app.route('/api/feedback', methods=['GET'])
        def get_feedback():
            df = self.data_handler.get_all_feedback()
            return jsonify(df.to_dict('records'))
            
    def run(self, port=5000):
        thread = threading.Thread(target=self.app.run, kwargs={'host':'0.0.0.0', 'port':port, 'debug':False})
        thread.daemon = True
        thread.start()

class LiveStreamSimulator:
    def __init__(self, data_handler, sentiment_analyzer, topic_classifier):
        self.data_handler = data_handler
        self.sentiment_analyzer = sentiment_analyzer
        self.topic_classifier = topic_classifier
        self.running = False
        
    def start_stream(self):
        """Simulate live feedback stream"""
        self.running = True
        
        sample_feedback = [
            "The doctor was very attentive and explained everything clearly.",
            "I had to wait 2 hours for my appointment. This is unacceptable!",
            "The billing department made a mistake on my insurance claim.",
            "The nurse was rude and unhelpful.",
            "The hospital room was spotless and well-maintained.",
            "Great treatment, I'm feeling much better now.",
            "The receptionist was friendly and efficient.",
            "My prescription cost way more than expected.",
            "The waiting area was crowded and noisy.",
            "Excellent care from the entire medical team."
        ]
        
        departments = ['Cardiology', 'Pediatrics', 'Emergency', 'Radiology', 'Surgery']
        
        def stream():
            while self.running:
                # Generate random feedback
                text = random.choice(sample_feedback)
                department = random.choice(departments)
                
                # Analyze
                primary_sentiment, sentiment_score = self.sentiment_analyzer.textblob_sentiment(text)
                topic, _ = self.topic_classifier.predict_topic(text)
                
                # Save
                self.data_handler.save_feedback(
                    text, primary_sentiment, sentiment_score, 
                    topic, department, 'LiveStream'
                )
                
                time.sleep(random.randint(5, 15))  # Random interval
                
        thread = threading.Thread(target=stream)
        thread.daemon = True
        thread.start()
        
    def stop_stream(self):
        self.running = False