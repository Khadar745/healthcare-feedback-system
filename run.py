#!/usr/bin/env python3
"""
Healthcare Feedback Intelligence System - Launcher
"""

import subprocess
import sys
import os
import nltk

def setup_environment():
    """Setup initial environment"""
    print("Setting up Healthcare Feedback Intelligence System...")
    
    # Create necessary directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models/saved', exist_ok=True)
    
    # Download NLTK data
    print("Checking NLTK data...")
    try: nltk.data.find('tokenizers/punkt')
    except LookupError: nltk.download('punkt')
        
    try: nltk.data.find('corpora/stopwords')
    except LookupError: nltk.download('stopwords')
        
    try: nltk.data.find('corpora/wordnet')
    except LookupError: nltk.download('wordnet')
        
    try: nltk.data.find('sentiment/vader_lexicon.zip')
    except LookupError: nltk.download('vader_lexicon')
    
    print("Setup complete!")

def start_api():
    """Start Flask API server"""
    print("Starting API server on http://localhost:5000...")
    from app import st
    # API will be started from main app

def main():
    print("="*50)
    print("Healthcare Feedback Intelligence System")
    print("="*50)
    
    # Setup environment
    setup_environment()
    
    # Run Streamlit app
    print("\nStarting Streamlit dashboard...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"])
    
if __name__ == "__main__":
    main()