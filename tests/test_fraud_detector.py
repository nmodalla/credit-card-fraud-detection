"""
Test suite for Credit Card Fraud Detection System
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock
import tempfile
import os

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from fraud_detector import CreditCardFraudDetector
from data_generator import CreditCardDataGenerator

class TestCreditCardFraudDetector:
    """Test cases for CreditCardFraudDetector class"""
    
    @pytest.fixture
    def sample_data(self):
        """Generate sample data for testing"""
        generator = CreditCardDataGenerator(seed=42)
        return generator.generate_dataset(n_transactions=1000, fraud_ratio=0.02)
    
    @pytest.fixture
    def detector(self):
        """Create detector instance with test configuration"""
        config = {
            'test_size': 0.3,
            'random_state': 42,
            'scaler': 'standard',
            'sampling_method': 'none',  # No sampling for faster tests
            'models': ['logistic'],  # Only one model for speed
            'cross_val_folds': 3,
            'feature_selection': False
        }
        return CreditCardFraudDetector(config)
    
    def test_initialization(self):
        """Test detector initialization"""
        detector = CreditCardFraudDetector()
        assert detector.config is not None
        assert 'test_size' in detector.config
        assert detector.data is None
        assert detector.models == {}
    
    def test_initialization_with_config(self):
        """Test detector initialization with custom config"""
        config = {'test_size': 0.25, 'scaler': 'robust'}
        detector = CreditCardFraudDetector(config)
        assert detector.config['test_size'] == 0.25
        assert detector.config['scaler'] == 'robust'
    
    def test_load_data_from_file(self, detector, sample_data):
        """Test loading data from CSV file"""
        # Save sample data to temporary file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            sample_data.to_csv(f.name, index=False)
            temp_file = f.name
        
        try:
            # Test loading
            loaded_data = detector.load_data(temp_file)
            assert isinstance(loaded_data, pd.DataFrame)
            assert len(loaded_data) == 1000
            assert 'Class' in loaded_data.columns
        finally:
            os.unlink(temp_file)
    
    def test_load_data_from_dataframe(self, detector, sample_data):
        """Test loading data from DataFrame"""
        # Add method to load from DataFrame
        detector.data = sample_data.copy()
        assert isinstance(detector.data, pd.DataFrame)
        assert len(detector.data) == 1000
    
    def test_preprocess_data(self, detector, sample_data):
        """Test data preprocessing"""
        detector.data = sample_data.copy()
        X, y = detector.preprocess_data()
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert len(X) == len(y)
        assert len(X) == 1000
        
        # Check that Time column was removed
        assert 'Time' not in X.columns
        
        # Check that scaling was applied
        assert X.values.dtype == np.float64
    
    def test_preprocess_data_missing_values(self, detector):
        """Test preprocessing with missing values"""
        # Create data with missing values
        data = pd.DataFrame({
            'V1': [1, 2, np.nan, 4],
            'V2': [5, np.nan, 7, 8],
            'Amount': [10, 20, 30, 40],
            'Class': [0, 1, 0, 1]
        })
        
        detector.data = data
        X, y = detector.preprocess_data()
        
        # Should handle missing values
        assert not X.isnull().any().any()
        assert len(X) == 4
    
    def test_split_data(self, detector, sample_data):
        """Test train-test split"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        
        assert detector.X_train is not None
        assert detector.X_test is not None
        assert detector.y_train is not None
        assert detector.y_test is not None
        
        # Check split ratios
        total_size = len(detector.X_train) + len(detector.X_test)
        assert len(detector.X_train) / total_size == pytest.approx(0.7, rel=1e-2)
        assert len(detector.X_test) / total_size == pytest.approx(0.3, rel=1e-2)
    
    def test_handle_imbalance_smote(self, detector, sample_data):
        """Test SMOTE sampling"""
        detector.config['sampling_method'] = 'smote'
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        
        X_resampled, y_resampled = detector.handle_imbalance()
        
        # SMOTE should increase the dataset size
        assert len(X_resampled) >= len(detector.X_train)
        assert len(y_resampled) >= len(detector.y_train)
        
        # Should have more balanced classes
        fraud_ratio = y_resampled.mean()
        original_fraud_ratio = detector.y_train.mean()
        assert fraud_ratio > original_fraud_ratio
    
    def test_handle_imbalance_none(self, detector, sample_data):
        """Test no sampling"""
        detector.config['sampling_method'] = 'none'
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        
        X_resampled, y_resampled = detector.handle_imbalance()
        
        # Should return original data
        assert len(X_resampled) == len(detector.X_train)
        assert len(y_resampled) == len(detector.y_train)
        assert X_resampled.equals(detector.X_train)
        assert y_resampled.equals(detector.y_train)
    
    def test_train_models(self, detector, sample_data):
        """Test model training"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        
        results = detector.train_models()
        
        assert isinstance(results, dict)
        assert 'logistic' in results
        assert 'model' in results['logistic']
        assert 'metrics' in results['logistic']
        assert 'training_time' in results['logistic']
        
        # Check metrics
        metrics = results['logistic']['metrics']
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'auc_pr']
        for metric in required_metrics:
            assert metric in metrics
            assert 0 <= metrics[metric] <= 1
    
    def test_train_models_no_data(self, detector):
        """Test model training without data"""
        with pytest.raises(ValueError, match="Data not prepared"):
            detector.train_models()
    
    def test_calculate_metrics(self, detector):
        """Test metrics calculation"""
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 0, 0, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.3, 0.8])
        
        metrics = detector._calculate_metrics(y_true, y_pred, y_prob)
        
        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'auc_pr']
        for metric in required_metrics:
            assert metric in metrics
            assert 0 <= metrics[metric] <= 1
    
    def test_save_model(self, detector, sample_data):
        """Test model saving"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = f.name
        
        try:
            detector.save_model(filepath=temp_file)
            assert os.path.exists(temp_file)
            assert os.path.getsize(temp_file) > 0
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_save_model_no_model(self, detector):
        """Test model saving without trained model"""
        with pytest.raises(ValueError, match="No best model found"):
            detector.save_model()
    
    def test_save_model_specific_model(self, detector, sample_data):
        """Test saving specific model"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = f.name
        
        try:
            detector.save_model(model_name='logistic', filepath=temp_file)
            assert os.path.exists(temp_file)
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_load_model(self, detector):
        """Test model loading"""
        # Create a mock model file
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            temp_file = f.name
        
        try:
            # Save a mock model first
            from sklearn.linear_model import LogisticRegression
            mock_model = LogisticRegression()
            import joblib
            joblib.dump(mock_model, temp_file)
            
            # Load it back
            loaded_model = detector.load_model(temp_file)
            assert isinstance(loaded_model, LogisticRegression)
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def test_predict_fraud(self, detector, sample_data):
        """Test fraud prediction"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        # Test with sample data
        test_data = detector.X_test.head(10)
        predictions = detector.predict_fraud(test_data)
        
        assert isinstance(predictions, np.ndarray)
        assert len(predictions) == 10
        assert all(pred in [0, 1] for pred in predictions)
    
    def test_predict_fraud_no_model(self, detector):
        """Test prediction without trained model"""
        with pytest.raises(ValueError, match="Scaler not fitted"):
            detector.predict_fraud(pd.DataFrame())
    
    def test_generate_report(self, detector, sample_data):
        """Test report generation"""
        detector.data = sample_data.copy()
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            temp_file = f.name
        
        try:
            report = detector.generate_report(temp_file)
            assert isinstance(report, str)
            assert len(report) > 0
            assert "CREDIT CARD FRAUD DETECTION REPORT" in report
            assert os.path.exists(temp_file)
        finally:
            if os.path.exists(temp_file):
                os.unlink(temp_file)


class TestDataGenerator:
    """Test cases for CreditCardDataGenerator class"""
    
    def test_initialization(self):
        """Test generator initialization"""
        generator = CreditCardDataGenerator(seed=42)
        assert generator.seed == 42
        assert len(generator.merchant_categories) > 0
        assert len(generator.regions) > 0
    
    def test_generate_normal_transaction(self):
        """Test normal transaction generation"""
        generator = CreditCardDataGenerator(seed=42)
        base_time = pd.Timestamp('2024-01-01 12:00:00')
        
        transaction = generator.generate_normal_transaction(base_time)
        
        assert isinstance(transaction, dict)
        assert 'Class' in transaction
        assert transaction['Class'] == 0  # Normal transaction
        assert 'Amount' in transaction
        assert 'Merchant_Category' in transaction
        assert 'Region' in transaction
        assert 'Time' in transaction
    
    def test_generate_fraud_transaction(self):
        """Test fraud transaction generation"""
        generator = CreditCardDataGenerator(seed=42)
        base_time = pd.Timestamp('2024-01-01 12:00:00')
        
        transaction = generator.generate_fraud_transaction(base_time)
        
        assert isinstance(transaction, dict)
        assert 'Class' in transaction
        assert transaction['Class'] == 1  # Fraud transaction
        assert 'Amount' in transaction
        assert 'Fraud_Type' in transaction
    
    def test_generate_dataset(self):
        """Test dataset generation"""
        generator = CreditCardDataGenerator(seed=42)
        
        dataset = generator.generate_dataset(
            n_transactions=100,
            fraud_ratio=0.02,
            start_date='2024-01-01',
            end_date='2024-01-02'
        )
        
        assert isinstance(dataset, pd.DataFrame)
        assert len(dataset) == 100
        assert 'Class' in dataset.columns
        assert 'Amount' in dataset.columns
        assert 'Time' in dataset.columns
        
        # Check fraud ratio
        fraud_count = dataset['Class'].sum()
        expected_fraud = 100 * 0.02
        assert abs(fraud_count - expected_fraud) <= 1  # Allow small rounding error
    
    def test_generate_real_time_data(self):
        """Test real-time data generation"""
        generator = CreditCardDataGenerator(seed=42)
        
        real_time_data = generator.generate_real_time_data(
            n_transactions=50,
            fraud_ratio=0.1
        )
        
        assert isinstance(real_time_data, pd.DataFrame)
        assert len(real_time_data) == 50
        assert 'Class' in real_time_data.columns
        
        # Check fraud ratio
        fraud_count = real_time_data['Class'].sum()
        expected_fraud = 50 * 0.1
        assert abs(fraud_count - expected_fraud) <= 1


class TestIntegration:
    """Integration tests for the complete fraud detection pipeline"""
    
    def test_full_pipeline(self):
        """Test the complete pipeline from data generation to prediction"""
        # Generate data
        generator = CreditCardDataGenerator(seed=42)
        data = generator.generate_dataset(n_transactions=500, fraud_ratio=0.02)
        
        # Train models
        config = {
            'test_size': 0.3,
            'random_state': 42,
            'sampling_method': 'none',
            'models': ['logistic'],
            'feature_selection': False
        }
        
        detector = CreditCardFraudDetector(config)
        detector.data = data.copy()
        detector.preprocess_data()
        detector.split_data()
        results = detector.train_models()
        
        # Test predictions
        test_data = detector.X_test.head(10)
        predictions = detector.predict_fraud(test_data)
        
        # Assertions
        assert len(predictions) == 10
        assert all(pred in [0, 1] for pred in predictions)
        assert 'logistic' in results
        assert results['logistic']['metrics']['f1_score'] >= 0
    
    def test_model_persistence(self):
        """Test model saving and loading"""
        # Generate and train model
        generator = CreditCardDataGenerator(seed=42)
        data = generator.generate_dataset(n_transactions=300, fraud_ratio=0.02)
        
        detector = CreditCardFraudDetector()
        detector.data = data.copy()
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pkl', delete=False) as f:
            model_file = f.name
        
        try:
            detector.save_model(filepath=model_file)
            
            # Create new detector and load model
            new_detector = CreditCardFraudDetector()
            loaded_model = new_detector.load_model(model_file)
            
            # Test predictions with loaded model
            test_data = detector.X_test.head(5)
            new_detector.scaler = detector.scaler  # Copy scaler for prediction
            predictions = new_detector.predict_fraud(test_data)
            
            assert len(predictions) == 5
            assert all(pred in [0, 1] for pred in predictions)
            
        finally:
            if os.path.exists(model_file):
                os.unlink(model_file)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
