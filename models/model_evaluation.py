import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

class ModelEvaluator:
    def __init__(self):
        self.metrics = {}
        
    def evaluate_sentiment_models(self, y_true, y_pred_dict):
        """Evaluate all sentiment models"""
        results = {}
        
        for model_name, y_pred in y_pred_dict.items():
            metrics = {
                'Accuracy': accuracy_score(y_true, y_pred),
                'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
                'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
                'F1 Score': f1_score(y_true, y_pred, average='weighted', zero_division=0)
            }
            results[model_name] = metrics
            
        self.metrics = results
        return results
        
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(f'Confusion Matrix - {model_name}')
        
        return fig
        
    def plot_roc_curve(self, y_true, y_proba, model_name):
        """Plot ROC curve for multi-class"""
        from sklearn.preprocessing import label_binarize
        
        n_classes = len(np.unique(y_true))
        y_true_bin = label_binarize(y_true, classes=np.unique(y_true))
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_proba[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f'Class {i} (AUC = {roc_auc:.2f})')
            
        ax.plot([0, 1], [0, 1], 'k--')
        ax.set_xlabel('False Positive Rate')
        ax.set_ylabel('True Positive Rate')
        ax.set_title(f'ROC Curves - {model_name}')
        ax.legend()
        
        return fig