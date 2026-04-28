import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import joblib
import os

class SentimentAnalyzer:
    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.logistic_model = LogisticRegression(max_iter=1000, random_state=42)
        self.naive_bayes_model = MultinomialNB()
        self.svm_model = SVC(kernel='linear', probability=True, random_state=42)
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.models = {}
        self.is_trained = False
        
    def train_models(self, texts, labels):
        """Train all ML models"""
        # Preprocess texts with TF-IDF
        X_tfidf = self.tfidf_vectorizer.fit_transform(texts)
        
        # Train Logistic Regression
        self.logistic_model.fit(X_tfidf, labels)
        
        # Train Naive Bayes
        self.naive_bayes_model.fit(X_tfidf, labels)
        
        # Train SVM
        self.svm_model.fit(X_tfidf, labels)
        
        self.is_trained = True
        self.models = {
            'logistic': self.logistic_model,
            'naive_bayes': self.naive_bayes_model,
            'svm': self.svm_model
        }
        
    def textblob_sentiment(self, text):
        """TextBlob sentiment analysis"""
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        
        if polarity > 0.1:
            return 'Positive', polarity
        elif polarity < -0.1:
            return 'Negative', polarity
        else:
            return 'Neutral', polarity
            
    def vader_sentiment(self, text):
        """VADER sentiment analysis"""
        scores = self.vader_analyzer.polarity_scores(text)
        compound = scores['compound']
        
        if compound >= 0.05:
            return 'Positive', compound
        elif compound <= -0.05:
            return 'Negative', compound
        else:
            return 'Neutral', compound
            
    def logistic_sentiment(self, text):
        """Logistic Regression sentiment prediction"""
        if not self.is_trained:
            return 'Neutral', 0.0
            
        X = self.tfidf_vectorizer.transform([text])
        pred = self.logistic_model.predict(X)[0]
        proba = self.logistic_model.predict_proba(X)[0]
        
        sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
        confidence = max(proba)
        
        return sentiment_map[pred], confidence
        
    def naive_bayes_sentiment(self, text):
        """Naive Bayes sentiment prediction"""
        if not self.is_trained:
            return 'Neutral', 0.0
            
        X = self.tfidf_vectorizer.transform([text])
        pred = self.naive_bayes_model.predict(X)[0]
        proba = self.naive_bayes_model.predict_proba(X)[0]
        
        sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
        confidence = max(proba)
        
        return sentiment_map[pred], confidence
        
    def svm_sentiment(self, text):
        """SVM sentiment prediction"""
        if not self.is_trained:
            return 'Neutral', 0.0
            
        X = self.tfidf_vectorizer.transform([text])
        pred = self.svm_model.predict(X)[0]
        proba = self.svm_model.predict_proba(X)[0]
        
        sentiment_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
        confidence = max(proba)
        
        return sentiment_map[pred], confidence
        
    def predict_all(self, text):
        """Run all sentiment models"""
        return {
            'TextBlob': self.textblob_sentiment(text),
            'VADER': self.vader_sentiment(text),
            'Logistic Regression': self.logistic_sentiment(text),
            'Naive Bayes': self.naive_bayes_sentiment(text),
            'SVM': self.svm_sentiment(text)
        }