# Credit Card Fraud Detection Project

A comprehensive Python project for detecting credit card fraud using advanced machine learning techniques, featuring multiple algorithms, comprehensive evaluation metrics, and real-time detection capabilities.

## Project Structure

```
credit_card_fraud_detection/
├── data/                   # Transaction datasets
├── src/                    # Source code
│   ├── fraud_detector.py  # Main fraud detection engine
│   └── data_generator.py  # Sample data generator
├── models/                 # Trained model files
├── notebooks/              # Jupyter notebooks for exploration
├── tests/                  # Unit tests
├── outputs/                # Reports and visualizations
├── configs/                # Configuration files
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Features

### 🔍 Advanced Fraud Detection
- **Multiple ML Algorithms**: Logistic Regression, Random Forest, XGBoost, LightGBM
- **Imbalanced Data Handling**: SMOTE, ADASYN, Undersampling, SMOTETomek
- **Feature Engineering**: PCA components, rolling statistics, time-based features
- **Real-time Detection**: Predict fraud for new transactions instantly

### 📊 Comprehensive Analysis
- **Performance Metrics**: Accuracy, Precision, Recall, F1-Score, AUC-ROC, AUC-PR
- **Visualizations**: ROC curves, confusion matrices, feature importance
- **Model Comparison**: Side-by-side performance analysis
- **Detailed Reporting**: Comprehensive text reports with insights

### 🛠️ Production Ready
- **Model Persistence**: Save and load trained models
- **Scalable Architecture**: Efficient data processing pipelines
- **Configuration Management**: Flexible parameter tuning
- **Extensible Design**: Easy to add new algorithms and features

## Installation

1. **Clone or download the project**
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### 1. Generate Sample Data (for testing)

```python
from src.data_generator import CreditCardDataGenerator

# Create generator
generator = CreditCardDataGenerator(seed=42)

# Generate 10,000 transactions with realistic fraud ratio
sample_data = generator.generate_dataset(
    n_transactions=10000,
    fraud_ratio=0.0172,  # ~1.72% fraud rate (realistic)
    start_date='2024-01-01',
    end_date='2024-01-31'
)

# Save to data directory
generator.save_data(sample_data, 'data/creditcard_sample.csv')
```

### 2. Train Fraud Detection Models

```python
from src.fraud_detector import CreditCardFraudDetector

# Initialize detector with custom configuration
config = {
    'test_size': 0.2,
    'scaler': 'robust',
    'sampling_method': 'smote',
    'models': ['logistic', 'random_forest', 'xgboost', 'lightgbm'],
    'feature_selection': True,
    'n_features': 20
}

detector = CreditCardFraudDetector(config)

# Load and preprocess data
detector.load_data('data/creditcard_sample.csv')
detector.preprocess_data()
detector.split_data()

# Train multiple models
results = detector.train_models()

# Create visualizations
detector.create_visualizations()

# Generate comprehensive report
detector.generate_report()
```

### 3. Real-time Fraud Detection

```python
# Load trained model
detector = CreditCardFraudDetector()
detector.load_model('models/best_model.pkl')

# New transaction data
new_transactions = pd.read_csv('data/new_transactions.csv')

# Predict fraud
fraud_predictions = detector.predict_fraud(new_transactions)

# Display results
print(f"Fraudulent transactions: {fraud_predictions.sum()}")
print(f"Legitimate transactions: {len(fraud_predictions) - fraud_predictions.sum()}")
```

## Data Format

The system expects CSV files with the following structure:

### Required Columns
- `Time`: Transaction timestamp or seconds since first transaction
- `Amount`: Transaction amount
- `Class`: Target variable (0: legitimate, 1: fraud)

### Optional Features
- `V1-V28`: PCA-transformed features (similar to real credit card datasets)
- Additional engineered features for enhanced detection

### Sample Data Structure
```csv
Time,V1,V2,V3,V4,V5,V6,V7,V8,V9,V10,V11,V12,V13,V14,V15,V16,V17,V18,V19,V20,V21,V22,V23,V24,V25,V26,V27,V28,Amount,Class
0.0,-1.359807,-0.072781,2.536347,1.378155,-0.338321,0.462388,0.239599,0.098698,0.363787,0.090794,-0.551600,-0.617801,0.991211,0.212238,0.069308,-0.377512,-0.523880,0.038732,-0.436990,0.207031,-0.081373,0.055401,-0.141680,-0.179870,-0.365960,-0.435970,0.133310,0.185310,149.62,0
```

## Configuration Options

### Model Configuration
```python
config = {
    'test_size': 0.2,              # Train-test split ratio
    'random_state': 42,            # Random seed for reproducibility
    'scaler': 'robust',            # 'standard' or 'robust' scaling
    'sampling_method': 'smote',    # 'smote', 'adasyn', 'undersample', 'smote_tomek', 'none'
    'models': ['logistic', 'random_forest', 'xgboost', 'lightgbm'],
    'cross_val_folds': 5,          # Cross-validation folds
    'feature_selection': True,     # Enable feature selection
    'n_features': 20               # Number of features to select
}
```

### Sampling Methods
- **SMOTE**: Synthetic Minority Over-sampling Technique
- **ADASYN**: Adaptive Synthetic Sampling
- **Undersampling**: Random majority class undersampling
- **SMOTETomek**: Combined SMOTE and Tomek links
- **None**: No sampling (use original imbalanced data)

## Usage Examples

### Basic Analysis
```python
# Quick fraud detection with default settings
detector = CreditCardFraudDetector()
detector.load_data('data/creditcard.csv')
detector.preprocess_data()
detector.split_data()

# Train models and get results
results = detector.train_models()

# View best model performance
best_model_name = max(results.keys(), key=lambda x: results[x]['metrics']['f1_score'])
print(f"Best model: {best_model_name}")
print(f"F1-Score: {results[best_model_name]['metrics']['f1_score']:.4f}")
```

### Advanced Configuration
```python
# Custom configuration for specific use case
config = {
    'sampling_method': 'smote_tomek',  # Better for highly imbalanced data
    'models': ['xgboost', 'lightgbm'],  # Focus on best performing models
    'feature_selection': True,
    'n_features': 15
}

detector = CreditCardFraudDetector(config)
# ... rest of the workflow
```

### Model Evaluation
```python
# Comprehensive evaluation
evaluation = detector.evaluate_models()

for model_name, metrics in evaluation.items():
    print(f"\n{model_name}:")
    print(f"  Precision: {metrics['metrics']['precision']:.4f}")
    print(f"  Recall: {metrics['metrics']['recall']:.4f}")
    print(f"  AUC-ROC: {metrics['metrics']['auc_roc']:.4f}")
```

## Performance Metrics

### Key Metrics for Fraud Detection
- **Precision**: Minimize false positives (legitimate transactions flagged as fraud)
- **Recall**: Catch as many fraudulent transactions as possible
- **F1-Score**: Balance between precision and recall
- **AUC-ROC**: Overall classification performance
- **AUC-PR**: Performance on imbalanced data

### Typical Performance Benchmarks
- **Accuracy**: 99%+ (due to class imbalance)
- **Precision**: 80%+ (minimize false alarms)
- **Recall**: 70%+ (catch most fraud)
- **F1-Score**: 75%+ (balanced performance)

## Advanced Features

### Real-time Monitoring
```python
# Continuous monitoring setup
def monitor_transactions():
    detector = CreditCardFraudDetector()
    detector.load_model('models/best_model.pkl')
    
    while True:
        # Get new transactions
        new_data = get_new_transactions()  # Your data source
        
        # Predict fraud
        predictions = detector.predict_fraud(new_data)
        
        # Alert on fraud detection
        if predictions.sum() > 0:
            send_alert(new_data[predictions == 1])
        
        time.sleep(60)  # Check every minute
```

### Model Retraining
```python
# Periodic model updates
def retrain_model():
    detector = CreditCardFraudDetector()
    
    # Load recent data
    recent_data = load_recent_transactions(days=30)
    
    # Retrain with new data
    detector.load_data(recent_data)
    detector.preprocess_data()
    detector.split_data()
    detector.train_models()
    
    # Save updated model
    detector.save_model('models/best_model.pkl')
```

## Dependencies

### Core Machine Learning
- **scikit-learn**: Traditional ML algorithms and preprocessing
- **xgboost**: Gradient boosting framework
- **lightgbm**: Light gradient boosting machine
- **imbalanced-learn**: Specialized sampling techniques

### Data Processing
- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scipy**: Scientific computing

### Visualization
- **matplotlib**: Basic plotting
- **seaborn**: Statistical visualization
- **plotly**: Interactive charts

### Utilities
- **joblib**: Model serialization
- **tqdm**: Progress bars
- **psutil**: System monitoring

## Troubleshooting

### Common Issues

1. **Memory Errors**:
   - Reduce dataset size or use chunking
   - Use `sampling_method='undersample'` for large datasets
   - Enable `feature_selection=True` to reduce dimensions

2. **Imbalanced Data**:
   - Use SMOTE or ADASYN for better performance
   - Focus on precision-recall metrics rather than accuracy
   - Consider ensemble methods

3. **Overfitting**:
   - Reduce model complexity
   - Increase cross-validation folds
   - Use regularization parameters

### Data Quality Tips
- Remove duplicate transactions
- Handle missing values appropriately
- Ensure consistent time formatting
- Validate amount ranges

## Model Performance Optimization

### Hyperparameter Tuning
```python
# Example: XGBoost hyperparameter tuning
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2]
}

grid_search = GridSearchCV(
    xgb.XGBClassifier(),
    param_grid,
    cv=5,
    scoring='f1'
)
```

### Feature Engineering
- Time-based features (hour, day of week, weekend)
- Amount-based features (log transformation, rolling statistics)
- Frequency features (transaction count per time window)
- Geographic features (region, distance from usual locations)

## Production Deployment

### API Integration
```python
# Flask API example
from flask import Flask, request, jsonify

app = Flask(__name__)
detector = CreditCardFraudDetector()
detector.load_model('models/best_model.pkl')

@app.route('/predict', methods=['POST'])
def predict_fraud():
    data = request.get_json()
    df = pd.DataFrame(data['transactions'])
    
    predictions = detector.predict_fraud(df)
    
    return jsonify({
        'predictions': predictions.tolist(),
        'fraud_count': int(predictions.sum())
    })
```

### Batch Processing
```python
# Process large datasets in chunks
def process_large_dataset(file_path, chunk_size=10000):
    detector = CreditCardFraudDetector()
    detector.load_model('models/best_model.pkl')
    
    results = []
    
    for chunk in pd.read_csv(file_path, chunksize=chunk_size):
        predictions = detector.predict_fraud(chunk)
        results.extend(predictions)
    
    return results
```

## Contributing

1. Add new algorithms to `fraud_detector.py`
2. Include unit tests in `tests/` directory
3. Update documentation for new features
4. Follow PEP 8 coding standards
5. Add performance benchmarks

## License

This project is open source and available under the MIT License.

## Support

For questions or issues:
1. Check the documentation above
2. Review the example usage
3. Examine generated reports for insights
4. Test with sample data first

## Ethical Considerations

- **Privacy**: Ensure transaction data is properly anonymized
- **Fairness**: Monitor for bias in fraud detection across demographics
- **Transparency**: Document model decisions and false positive rates
- **Compliance**: Follow financial regulations and data protection laws
