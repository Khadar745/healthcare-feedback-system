import streamlit as st
from datetime import datetime, timedelta
import pandas as pd

class AlertSystem:
    def __init__(self, threshold=0.3):
        self.threshold = threshold  # 30% negative reviews triggers alert
        self.alerts = []
        
    def check_alerts(self, df):
        """Check if negative reviews exceed threshold"""
        if len(df) == 0:
            return False
            
        negative_count = len(df[df['sentiment'] == 'Negative'])
        negative_percentage = negative_count / len(df)
        
        if negative_percentage > self.threshold:
            alert = {
                'timestamp': datetime.now(),
                'negative_percentage': negative_percentage,
                'total_reviews': len(df),
                'negative_count': negative_count,
                'message': f"⚠️ ALERT: {negative_percentage*100:.1f}% negative reviews detected! ({negative_count}/{len(df)})"
            }
            self.alerts.append(alert)
            return True
            
        return False
        
    def display_alerts(self):
        """Display alerts in Streamlit"""
        if self.alerts:
            for alert in self.alerts[-5:]:  # Show last 5 alerts
                st.error(alert['message'])
                
    def get_department_alerts(self, df):
        """Check alerts per department"""
        alerts = []
        
        for department in df['department'].unique():
            dept_df = df[df['department'] == department]
            negative_pct = len(dept_df[dept_df['sentiment'] == 'Negative']) / len(dept_df)
            
            if negative_pct > self.threshold:
                alerts.append({
                    'department': department,
                    'negative_percentage': negative_pct,
                    'total': len(dept_df)
                })
                
        return alerts