import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import time
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Import custom modules
from preprocessing.text_processor import TextPreprocessor
from models.sentiment_models import SentimentAnalyzer
from models.topic_model import TopicClassifier
from models.model_evaluation import ModelEvaluator
from utils.data_handlers import DataHandler, APIHandler, LiveStreamSimulator
from utils.alert_system import AlertSystem
from utils.report_generator import ReportGenerator

# Page configuration
st.set_page_config(
    page_title="Healthcare Feedback Intelligence System",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    :root {
        --primary-color: #2563eb;
        --secondary-color: #7c3aed;
        --success-color: #059669;
        --danger-color: #dc2626;
        --background-color: #f8fafc;
        --text-primary: #0f172a;
        --text-secondary: #475569;
        --card-bg: #ffffff;
        --border-color: #e2e8f0;
    }
    
    /* Main container styling */
    .stApp, [data-testid="stAppViewContainer"], .main {
        background-color: var(--background-color) !important;
        color: var(--text-primary);
        font-family: 'Inter', sans-serif;
    }
    
    /* Ensure all generic text is visible */
    .stMarkdown, p, span, label, .stText {
        color: var(--text-primary) !important;
    }
    
    /* Specific fix for file uploader labels and instructions */
    [data-testid="stFileUploader"] label, 
    [data-testid="stFileUploader"] section div {
        color: var(--text-primary) !important;
    }
    
    [data-testid="stFileUploader"] section {
        background-color: white !important;
        border: 2px dashed var(--border-color) !important;
        border-radius: 12px !important;
        padding: 20px !important;
    }
    
    /* Headings */
    h1, h2, h3, h4 {
        color: var(--text-primary) !important;
        font-family: 'Inter', sans-serif;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background-color: white !important;
        border-right: 1px solid var(--border-color);
    }
    
    [data-testid="stSidebar"] .stMarkdown, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--text-primary) !important;
    }
    
    /* Metric Cards styling */
    [data-testid="stMetric"] {
        background: white !important;
        padding: 20px !important;
        border-radius: 16px !important;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1) !important;
        border: 1px solid var(--border-color) !important;
    }
    
    [data-testid="stMetricLabel"] {
        color: var(--text-secondary) !important;
        font-weight: 500 !important;
    }
    
    [data-testid="stMetricValue"] {
        color: var(--primary-color) !important;
        font-weight: 700 !important;
    }
    
    /* Button Styling */
    .stButton>button, .stDownloadButton>button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.2rem !important;
        background: linear-gradient(135deg, var(--primary-color) 0%, #1d4ed8 100%) !important;
        color: white !important;
        border: none !important;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: 0 4px 6px -1px rgba(37, 99, 235, 0.2) !important;
        width: 100%;
    }
    
    .stButton>button:hover, .stDownloadButton>button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 15px -3px rgba(37, 99, 235, 0.3) !important;
        opacity: 0.95;
    }
    
    /* Custom utility classes */
    .metric-card {
        background: white;
        padding: 24px;
        border-radius: 16px;
        box-shadow: 0 10px 15px -3px rgba(0,0,0,0.1);
        border-left: 6px solid var(--primary-color);
        margin-bottom: 24px;
    }
    
    .stAlert {
        border-radius: 12px !important;
        border: none !important;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05) !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: var(--text-secondary);
    }
    
    .stTabs [aria-selected="true"] {
        background-color: white !important;
        color: var(--primary-color) !important;
        font-weight: 600 !important;
    }
    
    /* Input elements */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea {
        border-radius: 8px !important;
        border: 1px solid var(--border-color) !important;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 20px;
        color: var(--text-secondary);
        font-size: 0.9rem;
        border-top: 1px solid var(--border-color);
        margin-top: 50px;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_handler' not in st.session_state:
    st.session_state.data_handler = DataHandler()
if 'preprocessor' not in st.session_state:
    st.session_state.preprocessor = TextPreprocessor()
if 'sentiment_analyzer' not in st.session_state:
    st.session_state.sentiment_analyzer = SentimentAnalyzer()
if 'topic_classifier' not in st.session_state:
    st.session_state.topic_classifier = TopicClassifier()
if 'alert_system' not in st.session_state:
    st.session_state.alert_system = AlertSystem(threshold=0.3)
if 'report_generator' not in st.session_state:
    st.session_state.report_generator = ReportGenerator()
if 'live_stream' not in st.session_state:
    st.session_state.live_stream = None
if 'current_df' not in st.session_state:
    st.session_state.current_df = pd.DataFrame()
if 'api_handler' not in st.session_state:
    st.session_state.api_handler = APIHandler(
        st.session_state.data_handler,
        st.session_state.sentiment_analyzer,
        st.session_state.topic_classifier
    )
    st.session_state.api_handler.run()

# Title
st.title("🏥 AI-Powered Healthcare Feedback Intelligence System")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📊 Controls")
    
    # Data Source Selection
    data_source = st.radio(
        "Select Data Source",
        ["📁 CSV Upload", "📝 Manual Input", "🌊 Live Stream", "🔌 API"]
    )
    
    st.markdown("---")
    
    # Alert Threshold
    threshold = st.slider(
        "Alert Threshold (%)",
        min_value=0,
        max_value=100,
        value=30,
        step=5
    )
    st.session_state.alert_system.threshold = threshold / 100
    
    st.markdown("---")
    
    # Model Selection for Comparison
    st.subheader("Model Comparison")
    compare_models = st.multiselect(
        "Select models to compare",
        ["TextBlob", "VADER", "Logistic Regression", "Naive Bayes", "SVM"],
        default=["TextBlob", "VADER"]
    )
    
    st.markdown("---")
    
    # Report Export
    st.subheader("📄 Export Reports")
    report_format = st.selectbox("Format", ["CSV", "Excel", "PDF"])
    if st.button("Generate Report"):
        if not st.session_state.current_df.empty:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            if report_format == "CSV":
                filename = f"feedback_report_{timestamp}.csv"
                st.session_state.report_generator.export_csv(st.session_state.current_df, filename)
                with open(filename, 'rb') as f:
                    st.download_button("Download CSV", f, filename)
            elif report_format == "Excel":
                filename = f"feedback_report_{timestamp}.xlsx"
                st.session_state.report_generator.export_excel(st.session_state.current_df, filename)
                with open(filename, 'rb') as f:
                    st.download_button("Download Excel", f, filename)
            else:
                filename = f"feedback_report_{timestamp}.pdf"
                st.session_state.report_generator.export_pdf(st.session_state.current_df, filename)
                with open(filename, 'rb') as f:
                    st.download_button("Download PDF", f, filename)
        else:
            st.error("No data available to generate report")
            
    st.markdown("---")
    
    st.subheader("⚙️ Data Management")
    if st.button("🗑️ Clear Database"):
        st.session_state.data_handler.clear_database()
        st.session_state.current_df = pd.DataFrame()
        st.success("Database wiped clean!")
        time.sleep(1)
        st.rerun()

# Main content area - Vertical Layout
col1 = st.container()
col2 = st.container()

with col1:
    st.header("📥 Data Input")
    
    if data_source == "📁 CSV Upload":
        st.subheader("Upload Feedback Data")
        
        # Template download
        template_df = pd.DataFrame({'feedback_text': ['Great service!', 'Wait was too long'], 'department': ['General', 'Emergency']})
        st.download_button(
            label="📥 Download CSV Template",
            data=template_df.to_csv(index=False).encode('utf-8'),
            file_name="healthcare_feedback_template.csv",
            mime="text/csv",
        )
        
        uploaded_file = st.file_uploader("Upload CSV file", type=['csv'])
        if uploaded_file:
            try:
                logger.info("Starting CSV read...")
                start_time = time.time()
                df = pd.read_csv(uploaded_file)
                logger.info(f"CSV read complete in {time.time() - start_time:.2f}s")
                
                if 'feedback_text' in df.columns:
                    # Prevent infinite loop by checking if we already processed this file
                    if 'processed_file' not in st.session_state or st.session_state.processed_file != uploaded_file.name:
                        feedbacks = df['feedback_text'].tolist()
                        
                        # Process feedbacks
                        with st.spinner("Processing feedback..."):
                            logger.info(f"Starting feedback processing loop for {len(feedbacks)} items...")
                            loop_start = time.time()
                            batch_data = []
                            for i, feedback in enumerate(feedbacks):
                                if i % 100 == 0:
                                    logger.info(f"Processed {i} items...")
                                    
                                primary_sentiment, sentiment_score = st.session_state.sentiment_analyzer.textblob_sentiment(feedback)
                                topic, _ = st.session_state.topic_classifier.predict_topic(feedback)
                                
                                batch_data.append((
                                    feedback, primary_sentiment, sentiment_score,
                                    topic, "General", "CSV Upload"
                                ))
                            logger.info(f"Feedback processing loop complete in {time.time() - loop_start:.2f}s")
                            
                            # Save to database in batch
                            logger.info("Saving batch to database...")
                            db_start = time.time()
                            st.session_state.data_handler.save_feedbacks_batch(batch_data)
                            logger.info(f"Database save complete in {time.time() - db_start:.2f}s")
                            
                            # Mark as processed to prevent infinite loops on reruns
                            st.session_state.processed_file = uploaded_file.name
                            
                            # Refresh data
                            logger.info("Fetching refreshed data from DB...")
                            fetch_start = time.time()
                            st.session_state.current_df = st.session_state.data_handler.get_all_feedback()
                            logger.info(f"Data fetch complete in {time.time() - fetch_start:.2f}s")
                            
                            st.success(f"Successfully processed {len(feedbacks)} feedback entries from {uploaded_file.name}!")
                    else:
                        st.success(f"File {uploaded_file.name} is loaded and currently displayed.")
                else:
                    st.error("CSV must contain 'feedback_text' column")
            except Exception as e:
                st.error(f"Error reading CSV: {str(e)}")
                st.info("Tip: Ensure your CSV is properly formatted and text containing commas is enclosed in double quotes.")
                
    elif data_source == "📝 Manual Input":
        manual_text = st.text_area("Enter feedback text", height=150)
        department = st.selectbox("Department", ["General", "Cardiology", "Pediatrics", "Emergency", "Radiology", "Surgery"])
        
        if st.button("Submit Feedback"):
            if manual_text:
                processed_text = st.session_state.preprocessor.preprocess(manual_text)
                primary_sentiment, sentiment_score = st.session_state.sentiment_analyzer.textblob_sentiment(manual_text)
                topic, _ = st.session_state.topic_classifier.predict_topic(manual_text)
                
                st.session_state.data_handler.save_feedback(
                    manual_text, primary_sentiment, sentiment_score,
                    topic, department, "Manual"
                )
                
                st.success("Feedback submitted successfully!")
                st.session_state.current_df = st.session_state.data_handler.get_all_feedback()
                time.sleep(1)
                st.rerun()
            else:
                st.error("Please enter feedback text")
                
    elif data_source == "🌊 Live Stream":
        if st.button("Start Live Stream"):
            if st.session_state.live_stream is None:
                st.session_state.live_stream = LiveStreamSimulator(
                    st.session_state.data_handler,
                    st.session_state.sentiment_analyzer,
                    st.session_state.topic_classifier
                )
                st.session_state.live_stream.start_stream()
                st.success("Live stream started!")
                
        if st.button("Stop Live Stream"):
            if st.session_state.live_stream:
                st.session_state.live_stream.stop_stream()
                st.session_state.live_stream = None
                st.warning("Live stream stopped")
                
    elif data_source == "🔌 API":
        st.info("API is running on http://localhost:5000")
        st.code("""
        # POST to /api/feedback
        curl -X POST http://localhost:5000/api/feedback \\
          -H "Content-Type: application/json" \\
          -d '{"text":"Great service!", "department":"Cardiology"}'
        """, language="bash")

with col2:
    st.header("📊 Real-time Dashboard")
    
    # Refresh data
    if st.button("🔄 Refresh Data"):
        st.session_state.current_df = st.session_state.data_handler.get_all_feedback()
    
    if not st.session_state.current_df.empty:
        logger.info("Starting dashboard rendering...")
        render_start = time.time()
        df = st.session_state.current_df
        
        # Dashboard Header
        st.markdown('<div class="dashboard-header"><h2>📊 Analytics Dashboard</h2></div>', unsafe_allow_html=True)
        
        # Key Metrics
        logger.info("Rendering metrics...")
        col_metric1, col_metric2, col_metric3, col_metric4 = st.columns(4)
        
        with col_metric1:
            total = len(df)
            st.metric("Total Feedback", total)
            
        with col_metric2:
            positive = len(df[df['sentiment'] == 'Positive'])
            st.metric("Positive", positive, f"{(positive/total*100):.1f}%")
            
        with col_metric3:
            negative = len(df[df['sentiment'] == 'Negative'])
            st.metric("Negative", negative, f"{(negative/total*100):.1f}%")
            
        with col_metric4:
            avg_score = df['sentiment_score'].mean()
            st.metric("Avg Sentiment Score", f"{avg_score:.2f}")
            
        # Check alerts
        if st.session_state.alert_system.check_alerts(df):
            st.session_state.alert_system.display_alerts()
            
            # Department-specific alerts
            dept_alerts = st.session_state.alert_system.get_department_alerts(df)
            if dept_alerts:
                st.warning("⚠️ Department-specific alerts:")
                for alert in dept_alerts:
                    st.warning(f"{alert['department']}: {alert['negative_percentage']*100:.1f}% negative reviews")
        
        # Charts
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🎯 Topics", "🏥 Departments", "🤖 Model Comparison", "📝 Live Feed"])
        
        with tab1:
            col_chart1, col_chart2 = st.columns(2)
            
            with col_chart1:
                # Histogram of sentiment scores
                fig = px.histogram(df, x='sentiment_score', nbins=20, 
                                   title='Distribution of Sentiment Scores',
                                   color='sentiment',
                                   color_discrete_map={'Positive': '#22c55e', 'Neutral': '#94a3b8', 'Negative': '#ef4444'})
                fig.update_layout(height=400, xaxis_title="Sentiment Score", yaxis_title="Number of Feedbacks")
                st.plotly_chart(fig, use_container_width=True)
                
            with col_chart2:
                # Bar chart of sentiment categories
                sentiment_counts = df['sentiment'].value_counts().reset_index()
                sentiment_counts.columns = ['Sentiment', 'Count']
                fig = px.bar(sentiment_counts, x='Sentiment', y='Count', 
                             title='Total Feedback by Category',
                             color='Sentiment',
                             color_discrete_map={'Positive': '#22c55e', 'Neutral': '#94a3b8', 'Negative': '#ef4444'})
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
                
        with tab2:
            col_topic1, col_topic2 = st.columns(2)
            
            with col_topic1:
                # Topic distribution
                topic_counts = df['topic'].value_counts()
                fig = px.pie(values=topic_counts.values, names=topic_counts.index, 
                           title='Feedback Topics Distribution',
                           hole=0.4, color_discrete_sequence=px.colors.qualitative.Pastel)
                st.plotly_chart(fig, use_container_width=True)
            
            with col_topic2:
                @st.cache_resource
                def get_wordcloud(text):
                    logger.info("Generating WordCloud (cache miss)...")
                    wc_start = time.time()
                    from wordcloud import WordCloud
                    result = WordCloud(width=800, height=400, 
                                     background_color='white',
                                     colormap='viridis').generate(text)
                    logger.info(f"WordCloud generated in {time.time() - wc_start:.2f}s")
                    return result
                
                st.subheader("Word Cloud")
                text_combined = " ".join(df['text'].tolist())
                if text_combined:
                    wordcloud = get_wordcloud(text_combined)
                    
                    import matplotlib.pyplot as plt
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.imshow(wordcloud, interpolation='bilinear')
                    ax.axis('off')
                    st.pyplot(fig)
            
            # Topic sentiment analysis
            st.subheader("Sentiment by Topic")
            topic_sentiment = df.groupby(['topic', 'sentiment']).size().unstack(fill_value=0)
            fig = px.bar(topic_sentiment, barmode='group', title='Sentiment Distribution per Topic')
            st.plotly_chart(fig, use_container_width=True)
            
        with tab3:
            # Department performance
            dept_scores = st.session_state.data_handler.get_department_scores()
            
            if not dept_scores.empty:
                fig = px.bar(dept_scores, x='department', y='avg_score', 
                           title='Department Performance Scores',
                           color='avg_score', color_continuous_scale='RdYlGn')
                st.plotly_chart(fig, use_container_width=True)
                
                # Department metrics table
                st.dataframe(dept_scores)
                
        with tab4:
            if st.button("Run Model Comparison"):
                if len(df) > 0:
                    # Prepare data for evaluation
                    texts = df['text'].tolist()
                    true_labels = df['sentiment'].map({'Negative': 0, 'Neutral': 1, 'Positive': 2}).tolist()
                    
                    # Train models
                    processed_texts = [st.session_state.preprocessor.preprocess(t) for t in texts]
                    st.session_state.sentiment_analyzer.train_models(processed_texts, true_labels)
                    
                    # Make predictions
                    y_pred_dict = {}
                    for model_name in compare_models:
                        if model_name == 'TextBlob':
                            preds = [st.session_state.sentiment_analyzer.textblob_sentiment(t)[0] for t in texts]
                        elif model_name == 'VADER':
                            preds = [st.session_state.sentiment_analyzer.vader_sentiment(t)[0] for t in texts]
                        elif model_name == 'Logistic Regression':
                            preds = [st.session_state.sentiment_analyzer.logistic_sentiment(t)[0] for t in texts]
                        elif model_name == 'Naive Bayes':
                            preds = [st.session_state.sentiment_analyzer.naive_bayes_sentiment(t)[0] for t in texts]
                        else:
                            preds = [st.session_state.sentiment_analyzer.svm_sentiment(t)[0] for t in texts]
                        
                        preds_encoded = [{'Negative':0, 'Neutral':1, 'Positive':2}[p] for p in preds]
                        y_pred_dict[model_name] = preds_encoded
                    
                    # Evaluate
                    evaluator = ModelEvaluator()
                    results = evaluator.evaluate_sentiment_models(true_labels, y_pred_dict)
                    
                    # Display results
                    results_df = pd.DataFrame(results).T
                    st.dataframe(results_df.style.highlight_max(axis=0))
                    
                    # Confusion matrix for best model
                    best_model = max(results, key=lambda x: results[x]['F1 Score'])
                    st.subheader(f"Confusion Matrix - {best_model}")
                    fig = evaluator.plot_confusion_matrix(true_labels, y_pred_dict[best_model], best_model)
                    st.pyplot(fig)
                else:
                    st.warning("Not enough data for evaluation")
                    
        with tab5:
            # Live feed of recent feedback
            recent_feedback = df.head(20)
            
            for _, row in recent_feedback.iterrows():
                sentiment_color = {
                    'Positive': '🟢',
                    'Neutral': '🟡',
                    'Negative': '🔴'
                }.get(row['sentiment'], '⚪')
                
                with st.expander(f"{sentiment_color} {row['text'][:100]}..."):
                    st.write(f"**Full Text:** {row['text']}")
                    st.write(f"**Sentiment:** {row['sentiment']} (Score: {row['sentiment_score']:.2f})")
                    st.write(f"**Topic:** {row['topic']}")
                    st.write(f"**Department:** {row['department']}")
                    st.write(f"**Time:** {row['timestamp']}")
                    
    else:
        st.info("No data available. Please upload data or submit feedback to get started.")

# Footer
st.markdown('<div class="footer">© 2024 AI-Powered Healthcare Feedback Intelligence System | Powered by Streamlit & Machine Learning</div>', unsafe_allow_html=True)