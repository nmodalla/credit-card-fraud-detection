"""
Credit Card Fraud Detection System

This module provides comprehensive tools for detecting credit card fraud using
machine learning techniques including data preprocessing, model training, and evaluation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_auc_score, roc_curve, precision_recall_curve,
                           average_precision_score, accuracy_score, precision_score, 
                           recall_score, f1_score)
from sklearn.feature_selection import SelectKBest, f_classif
import xgboost as xgb
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
import joblib
import warnings
from typing import Dict, List, Tuple, Optional, Any
import time
from datetime import datetime
warnings.filterwarnings('ignore')

class CreditCardFraudDetector:
    """
    Comprehensive credit card fraud detection system
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the fraud detector
        
        Args:
            config: Configuration dictionary for model parameters
        """
        self.config = config or self._default_config()
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.models = {}
        self.best_model = None
        self.feature_importance = None
        self.training_history = []
        
    def _default_config(self) -> Dict:
        """Default configuration for the fraud detector"""
        return {
            'test_size': 0.2,
            'random_state': 42,
            'scaler': 'robust',  # 'standard' or 'robust'
            'sampling_method': 'smote',  # 'smote', 'adasyn', 'undersample', 'none'
            'models': ['logistic', 'random_forest', 'xgboost'],
            'cross_val_folds': 5,
            'feature_selection': True,
            'n_features': 20
        }
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load credit card transaction data
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Loaded DataFrame
        """
        try:
            self.data = pd.read_csv(file_path)
            print(f"Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
            
            # Display basic info
            print(f"Fraud cases: {self.data['Class'].sum()} ({self.data['Class'].mean()*100:.3f}%)")
            print(f"Legitimate cases: {len(self.data) - self.data['Class'].sum()} ({(1-self.data['Class'].mean())*100:.3f}%)")
            
            return self.data
        except Exception as e:
            raise Exception(f"Error loading data: {str(e)}")
    
    def load_data_from_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Load data from DataFrame
        
        Args:
            df: DataFrame with transaction data
            
        Returns:
            Loaded DataFrame
        """
        self.data = df.copy()
        print(f"Data loaded from DataFrame: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
        
        # Display basic info
        if 'Class' in self.data.columns:
            print(f"Fraud cases: {self.data['Class'].sum()} ({self.data['Class'].mean()*100:.3f}%)")
            print(f"Legitimate cases: {len(self.data) - self.data['Class'].sum()} ({(1-self.data['Class'].mean())*100:.3f}%)")
        
        return self.data
    
    def preprocess_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Preprocess the data for fraud detection
        
        Returns:
            Tuple of (features, target)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_data() first.")
        
        df = self.data.copy()
        
        # Check for missing values
        if df.isnull().sum().sum() > 0:
            print("Warning: Missing values detected. Filling with median...")
            df = df.fillna(df.median())
        
        # Separate features and target
        if 'Class' in df.columns:
            X = df.drop('Class', axis=1)
            y = df['Class']
        else:
            raise ValueError("Target column 'Class' not found in data")
        
        # Remove Time column if present (not useful for fraud detection)
        if 'Time' in X.columns:
            X = X.drop('Time', axis=1)
        
        # Feature scaling
        if self.config['scaler'] == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = RobustScaler()
        
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        # Feature selection
        if self.config['feature_selection']:
            selector = SelectKBest(f_classif, k=min(self.config['n_features'], X_scaled.shape[1]))
            X_selected = selector.fit_transform(X_scaled, y)
            selected_features = X.columns[selector.get_support()].tolist()
            X_scaled = pd.DataFrame(X_selected, columns=selected_features)
            self.feature_importance = pd.DataFrame({
                'feature': selected_features,
                'score': selector.scores_[selector.get_support()]
            }).sort_values('score', ascending=False)
            print(f"Selected {len(selected_features)} best features")
        
        self.processed_data = (X_scaled, y)
        return X_scaled, y
    
    def split_data(self) -> None:
        """Split data into training and testing sets"""
        if not hasattr(self, 'processed_data'):
            raise ValueError("Data not preprocessed. Call preprocess_data() first.")
        
        X, y = self.processed_data
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, 
            test_size=self.config['test_size'],
            random_state=self.config['random_state'],
            stratify=y
        )
        
        print(f"Training set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        print(f"Training fraud cases: {self.y_train.sum()} ({self.y_train.mean()*100:.3f}%)")
        print(f"Test fraud cases: {self.y_test.sum()} ({self.y_test.mean()*100:.3f}%)")
    
    def handle_imbalance(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle class imbalance using various sampling techniques
        
        Returns:
            Resampled training data
        """
        if self.X_train is None:
            raise ValueError("Data not split. Call split_data() first.")
        
        X_resampled, y_resampled = self.X_train, self.y_train
        
        if self.config['sampling_method'] == 'smote':
            sampler = SMOTE(random_state=self.config['random_state'])
            X_resampled, y_resampled = sampler.fit_resample(X_resampled, y_resampled)
        elif self.config['sampling_method'] == 'adasyn':
            sampler = ADASYN(random_state=self.config['random_state'])
            X_resampled, y_resampled = sampler.fit_resample(X_resampled, y_resampled)
        elif self.config['sampling_method'] == 'undersample':
            sampler = RandomUnderSampler(random_state=self.config['random_state'])
            X_resampled, y_resampled = sampler.fit_resample(X_resampled, y_resampled)
        elif self.config['sampling_method'] == 'smote_tomek':
            sampler = SMOTETomek(random_state=self.config['random_state'])
            X_resampled, y_resampled = sampler.fit_resample(X_resampled, y_resampled)
        
        print(f"Original training size: {len(self.X_train)}")
        print(f"Resampled training size: {len(X_resampled)}")
        print(f"Resampled fraud cases: {y_resampled.sum()} ({y_resampled.mean()*100:.1f}%)")
        
        return X_resampled, y_resampled
    
    def train_models(self) -> Dict[str, Any]:
        """
        Train multiple machine learning models
        
        Returns:
            Dictionary containing trained models and their performance
        """
        if self.X_train is None:
            raise ValueError("Data not prepared. Call split_data() and handle_imbalance() first.")
        
        # Handle imbalance
        X_resampled, y_resampled = self.handle_imbalance()
        
        # Define models
        models_config = {
            'logistic': LogisticRegression(
                random_state=self.config['random_state'],
                max_iter=1000,
                class_weight='balanced'
            ),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=self.config['random_state'],
                class_weight='balanced',
                n_jobs=-1
            ),
            'xgboost': xgb.XGBClassifier(
                n_estimators=100,
                random_state=self.config['random_state'],
                eval_metric='logloss',
                use_label_encoder=False,
                scale_pos_weight=len(y_resampled[y_resampled==0]) / len(y_resampled[y_resampled==1])
            )
        }
        
        results = {}
        
        for model_name, model in models_config.items():
            if model_name in self.config['models']:
                print(f"\nTraining {model_name}...")
                start_time = time.time()
                
                # Train model
                model.fit(X_resampled, y_resampled)
                
                # Make predictions
                y_pred = model.predict(self.X_test)
                y_prob = model.predict_proba(self.X_test)[:, 1]
                
                # Calculate metrics
                metrics = self._calculate_metrics(self.y_test, y_pred, y_prob)
                training_time = time.time() - start_time
                
                results[model_name] = {
                    'model': model,
                    'metrics': metrics,
                    'training_time': training_time
                }
                
                self.models[model_name] = model
                
                print(f"  Accuracy: {metrics['accuracy']:.4f}")
                print(f"  Precision: {metrics['precision']:.4f}")
                print(f"  Recall: {metrics['recall']:.4f}")
                print(f"  F1-Score: {metrics['f1_score']:.4f}")
                print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
                print(f"  Training time: {training_time:.2f}s")
        
        # Find best model based on F1-score
        best_model_name = max(results.keys(), key=lambda x: results[x]['metrics']['f1_score'])
        self.best_model = results[best_model_name]['model']
        self.best_model_name = best_model_name
        
        print(f"\n🏆 Best model: {best_model_name} (F1-Score: {results[best_model_name]['metrics']['f1_score']:.4f})")
        
        return results
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive metrics for model evaluation"""
        return {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred),
            'auc_roc': roc_auc_score(y_true, y_prob),
            'auc_pr': average_precision_score(y_true, y_prob)
        }
    
    def evaluate_models(self) -> Dict[str, Dict]:
        """
        Comprehensive evaluation of all trained models
        
        Returns:
            Detailed evaluation results
        """
        if not self.models:
            raise ValueError("No models trained. Call train_models() first.")
        
        evaluation_results = {}
        
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name}...")
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)[:, 1]
            
            # Metrics
            metrics = self._calculate_metrics(self.y_test, y_pred, y_prob)
            
            # Confusion matrix
            cm = confusion_matrix(self.y_test, y_pred)
            
            # Classification report
            report = classification_report(self.y_test, y_pred, output_dict=True)
            
            evaluation_results[model_name] = {
                'metrics': metrics,
                'confusion_matrix': cm,
                'classification_report': report
            }
        
        return evaluation_results
    
    def create_visualizations(self, output_dir: str = 'outputs') -> None:
        """
        Create comprehensive visualizations for fraud detection analysis
        
        Args:
            output_dir: Directory to save visualization files
        """
        if not self.models:
            raise ValueError("No models trained. Call train_models() first.")
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        
        # 1. Model Comparison
        self._plot_model_comparison(output_dir)
        
        # 2. Confusion Matrices
        self._plot_confusion_matrices(output_dir)
        
        # 3. ROC Curves
        self._plot_roc_curves(output_dir)
        
        # 4. Precision-Recall Curves
        self._plot_precision_recall_curves(output_dir)
        
        # 5. Feature Importance (if available)
        if self.feature_importance is not None:
            self._plot_feature_importance(output_dir)
        
        print(f"Visualizations saved to {output_dir}/")
    
    def _plot_model_comparison(self, output_dir: str) -> None:
        """Plot model performance comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']
        model_names = list(self.models.keys())
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        for i, metric in enumerate(metrics):
            ax = axes[i//3, i%3] if i < 6 else axes[1, 2]
            values = []
            
            for model_name in model_names:
                y_pred = self.models[model_name].predict(self.X_test)
                y_prob = self.models[model_name].predict_proba(self.X_test)[:, 1]
                metric_value = self._calculate_metrics(self.y_test, y_pred, y_prob)[metric]
                values.append(metric_value)
            
            bars = ax.bar(model_names, values, color=['skyblue', 'lightgreen', 'orange', 'pink'])
            ax.set_title(f'{metric.replace("_", " ").title()}')
            ax.set_ylabel('Score')
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom')
            
            ax.grid(True, alpha=0.3)
        
        # Remove empty subplot
        if len(metrics) < 6:
            fig.delaxes(axes[1, 2])
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_confusion_matrices(self, output_dir: str) -> None:
        """Plot confusion matrices for all models"""
        n_models = len(self.models)
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Confusion Matrices', fontsize=16, fontweight='bold')
        
        for i, (model_name, model) in enumerate(self.models.items()):
            ax = axes[i//2, i%2]
            y_pred = model.predict(self.X_test)
            cm = confusion_matrix(self.y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['Legitimate', 'Fraud'],
                       yticklabels=['Legitimate', 'Fraud'])
            ax.set_title(f'{model_name.replace("_", " ").title()}')
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_roc_curves(self, output_dir: str) -> None:
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, model in self.models.items():
            y_prob = model.predict_proba(self.X_test)[:, 1]
            fpr, tpr, _ = roc_curve(self.y_test, y_prob)
            auc = roc_auc_score(self.y_test, y_prob)
            
            plt.plot(fpr, tpr, label=f'{model_name.replace("_", " ").title()} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(f'{output_dir}/roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_precision_recall_curves(self, output_dir: str) -> None:
        """Plot Precision-Recall curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for model_name, model in self.models.items():
            y_prob = model.predict_proba(self.X_test)[:, 1]
            precision, recall, _ = precision_recall_curve(self.y_test, y_prob)
            auc_pr = average_precision_score(self.y_test, y_prob)
            
            plt.plot(recall, precision, label=f'{model_name.replace("_", " ").title()} (AUC = {auc_pr:.3f})')
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(f'{output_dir}/precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def _plot_feature_importance(self, output_dir: str) -> None:
        """Plot feature importance"""
        if self.feature_importance is None:
            return
        
        plt.figure(figsize=(12, 8))
        top_features = self.feature_importance.head(15)
        
        plt.barh(top_features['feature'], top_features['score'])
        plt.xlabel('Feature Importance Score')
        plt.ylabel('Features')
        plt.title('Top 15 Most Important Features')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3)
        
        plt.savefig(f'{output_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, model_name: str = None, filepath: str = 'models/best_model.pkl') -> None:
        """
        Save trained model to disk
        
        Args:
            model_name: Name of the model to save (None for best model)
            filepath: Path to save the model
        """
        if model_name is None:
            if self.best_model is None:
                raise ValueError("No best model found. Train models first.")
            model = self.best_model
        else:
            model = self.models.get(model_name)
            if model is None:
                raise ValueError(f"Model '{model_name}' not found. Available models: {list(self.models.keys())}")
        
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        joblib.dump(model, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> Any:
        """
        Load trained model from disk
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded model
        """
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model
    
    def predict_fraud(self, transaction_data: pd.DataFrame, model_name: str = None) -> np.ndarray:
        """
        Predict fraud for new transactions
        
        Args:
            transaction_data: New transaction data
            model_name: Name of the model to use (None for best model)
            
        Returns:
            Fraud predictions (0: legitimate, 1: fraud)
        """
        if model_name is None:
            model = self.best_model
        else:
            model = self.models.get(model_name)
        
        if model is None:
            raise ValueError("Model not found")
        
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Call preprocess_data() first.")
        
        # Preprocess the new data
        if 'Time' in transaction_data.columns:
            transaction_data = transaction_data.drop('Time', axis=1)
        
        # Scale the data
        scaled_data = self.scaler.transform(transaction_data)
        
        # Make predictions
        predictions = model.predict(scaled_data)
        
        return predictions
    
    def generate_report(self, output_file: str = 'outputs/fraud_detection_report.txt') -> str:
        """
        Generate comprehensive fraud detection report
        
        Args:
            output_file: Path to save the report
            
        Returns:
            Report text
        """
        if not self.models:
            raise ValueError("No models trained. Call train_models() first.")
        
        report_lines = []
        report_lines.append("=" * 60)
        report_lines.append("CREDIT CARD FRAUD DETECTION REPORT")
        report_lines.append("=" * 60)
        report_lines.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append("")
        
        # Data overview
        report_lines.append("DATA OVERVIEW")
        report_lines.append("-" * 20)
        if self.data is not None:
            total_transactions = len(self.data)
            fraud_cases = self.data['Class'].sum()
            fraud_percentage = (fraud_cases / total_transactions) * 100
            
            report_lines.append(f"Total Transactions: {total_transactions:,}")
            report_lines.append(f"Fraud Cases: {fraud_cases:,} ({fraud_percentage:.3f}%)")
            report_lines.append(f"Legitimate Cases: {total_transactions - fraud_cases:,} ({100-fraud_percentage:.3f}%)")
        report_lines.append("")
        
        # Model performance
        report_lines.append("MODEL PERFORMANCE")
        report_lines.append("-" * 20)
        
        for model_name, model in self.models.items():
            y_pred = model.predict(self.X_test)
            y_prob = model.predict_proba(self.X_test)[:, 1]
            metrics = self._calculate_metrics(self.y_test, y_pred, y_prob)
            
            report_lines.append(f"\n{model_name.replace('_', ' ').title()}:")
            report_lines.append(f"  Accuracy: {metrics['accuracy']:.4f}")
            report_lines.append(f"  Precision: {metrics['precision']:.4f}")
            report_lines.append(f"  Recall: {metrics['recall']:.4f}")
            report_lines.append(f"  F1-Score: {metrics['f1_score']:.4f}")
            report_lines.append(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
            report_lines.append(f"  AUC-PR: {metrics['auc_pr']:.4f}")
        
        # Best model
        best_model_name = max(self.models.keys(), 
                            key=lambda x: self._calculate_metrics(
                                self.y_test, 
                                self.models[x].predict(self.X_test),
                                self.models[x].predict_proba(self.X_test)[:, 1]
                            )['f1_score'])
        
        report_lines.append(f"\n🏆 Best Model: {best_model_name.replace('_', ' ').title()}")
        
        # Configuration
        report_lines.append("\nCONFIGURATION")
        report_lines.append("-" * 20)
        report_lines.append(f"Test Size: {self.config['test_size']}")
        report_lines.append(f"Scaler: {self.config['scaler']}")
        report_lines.append(f"Sampling Method: {self.config['sampling_method']}")
        report_lines.append(f"Feature Selection: {self.config['feature_selection']}")
        
        report_text = "\n".join(report_lines)
        
        # Save report
        import os
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        with open(output_file, 'w') as f:
            f.write(report_text)
        
        print(f"Report saved to {output_file}")
        return report_text

if __name__ == "__main__":
    # Example usage
    detector = CreditCardFraudDetector()
    
    # Load and process data (uncomment when you have data)
    # detector.load_data('data/creditcard.csv')
    # detector.preprocess_data()
    # detector.split_data()
    # results = detector.train_models()
    # detector.create_visualizations()
    # detector.generate_report()
    
    print("Credit Card Fraud Detector initialized. Load data to begin analysis.")
