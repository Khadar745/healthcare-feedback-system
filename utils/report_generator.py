import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from datetime import datetime
import matplotlib.pyplot as plt
import io
import base64

class ReportGenerator:
    def __init__(self):
        self.styles = getSampleStyleSheet()
        
    def export_csv(self, df, filename):
        """Export to CSV"""
        df.to_csv(filename, index=False)
        return filename
        
    def export_excel(self, df, filename):
        """Export to Excel with multiple sheets"""
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name='Feedback Data', index=False)
            
            # Summary statistics
            summary = pd.DataFrame({
                'Metric': ['Total Feedback', 'Positive', 'Neutral', 'Negative'],
                'Count': [
                    len(df),
                    len(df[df['sentiment'] == 'Positive']),
                    len(df[df['sentiment'] == 'Neutral']),
                    len(df[df['sentiment'] == 'Negative'])
                ]
            })
            summary.to_excel(writer, sheet_name='Summary', index=False)
            
            # Department breakdown
            dept_summary = df.groupby(['department', 'sentiment']).size().unstack(fill_value=0)
            dept_summary.to_excel(writer, sheet_name='Department Analysis')
            
        return filename
        
    def export_pdf(self, df, filename):
        """Export to PDF report"""
        doc = SimpleDocTemplate(filename, pagesize=letter)
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=24,
            textColor=colors.HexColor('#003366'),
            alignment=1
        )
        title = Paragraph("Healthcare Feedback Report", title_style)
        story.append(title)
        story.append(Spacer(1, 0.2*inch))
        
        # Date
        date_style = ParagraphStyle(
            'DateStyle',
            parent=self.styles['Normal'],
            alignment=2
        )
        date_text = Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", date_style)
        story.append(date_text)
        story.append(Spacer(1, 0.3*inch))
        
        # Summary statistics
        summary_data = [
            ['Metric', 'Value'],
            ['Total Feedback', len(df)],
            ['Positive Reviews', len(df[df['sentiment'] == 'Positive'])],
            ['Neutral Reviews', len(df[df['sentiment'] == 'Neutral'])],
            ['Negative Reviews', len(df[df['sentiment'] == 'Negative'])],
            ['Positive Rate', f"{(len(df[df['sentiment'] == 'Positive'])/len(df)*100):.1f}%"],
            ['Negative Rate', f"{(len(df[df['sentiment'] == 'Negative'])/len(df)*100):.1f}%"]
        ]
        
        summary_table = Table(summary_data, colWidths=[2*inch, 2*inch])
        summary_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        story.append(summary_table)
        story.append(Spacer(1, 0.3*inch))
        
        # Sample feedback
        story.append(Paragraph("Sample Feedback", self.styles['Heading2']))
        story.append(Spacer(1, 0.1*inch))
        
        sample_data = [['Feedback', 'Sentiment', 'Topic']]
        for _, row in df.head(10).iterrows():
            sample_data.append([row['text'][:50] + '...', row['sentiment'], row['topic']])
            
        sample_table = Table(sample_data, colWidths=[3*inch, 1*inch, 1.5*inch])
        sample_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.black),
            ('FONTSIZE', (0, 1), (-1, -1), 8)
        ]))
        
        story.append(sample_table)
        
        # Build PDF
        doc.build(story)
        return filename