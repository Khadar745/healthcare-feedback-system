from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import numpy as np

class TopicClassifier:
    def __init__(self):
        self.topics = ['Waiting Time', 'Billing', 'Staff Behavior', 'Cleanliness', 'Treatment Quality']
        self.vectorizer = TfidfVectorizer(max_features=1000)
        self.classifier = MultinomialNB()
        self.is_trained = False
        
        # Keywords for each topic
        self.keywords = {
            'Waiting Time': ['wait', 'delay', 'long', 'time', 'appointment', 'queue', 'late', 'quick'],
            'Billing': ['bill', 'cost', 'price', 'expensive', 'insurance', 'payment', 'charge', 'money'],
            'Staff Behavior': ['staff', 'nurse', 'doctor', 'rude', 'friendly', 'helpful', 'behavior', 'attitude'],
            'Cleanliness': ['clean', 'dirty', 'hygiene', 'sanitary', 'germ', 'sterile', 'mess', 'tidy'],
            'Treatment Quality': ['treatment', 'care', 'medicine', 'procedure', 'diagnosis', 'recovery', 'effective', 'result']
        }
        
    def train(self, texts, labels):
        """Train the topic classifier"""
        X = self.vectorizer.fit_transform(texts)
        self.classifier.fit(X, labels)
        self.is_trained = True
        
    def predict_topic(self, text):
        """Predict topic for a single text"""
        if self.is_trained:
            X = self.vectorizer.transform([text])
            topic_idx = self.classifier.predict(X)[0]
            probabilities = self.classifier.predict_proba(X)[0]
            confidence = max(probabilities)
            return self.topics[topic_idx], confidence
        else:
            # Fallback to keyword matching
            return self.keyword_based_topic(text)
            
    def keyword_based_topic(self, text):
        """Fallback method using keyword matching"""
        text_lower = text.lower()
        scores = {}
        
        for topic, keywords in self.keywords.items():
            score = sum(1 for keyword in keywords if keyword in text_lower)
            scores[topic] = score
            
        if max(scores.values()) > 0:
            best_topic = max(scores, key=scores.get)
            confidence = scores[best_topic] / len(self.keywords[best_topic])
            return best_topic, confidence
        else:
            return 'General Feedback', 0.5