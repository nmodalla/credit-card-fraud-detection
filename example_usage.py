"""
Example Usage Script for Credit Card Fraud Detection

This script demonstrates how to use the Credit Card Fraud Detection tools
with sample data generation and comprehensive analysis.
"""

import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_generator import CreditCardDataGenerator
from fraud_detector import CreditCardFraudDetector

def main():
    """Main example usage function"""
    
    print("=" * 70)
    print("CREDIT CARD FRAUD DETECTION - EXAMPLE USAGE")
    print("=" * 70)
    
    # Step 1: Generate sample data
    print("\n1. Generating sample credit card transaction data...")
    generator = CreditCardDataGenerator(seed=42)
    
    # Generate 10,000 transactions with realistic fraud ratio
    sample_data = generator.generate_dataset(
        n_transactions=10000,
        fraud_ratio=0.0172,  # ~1.72% fraud rate (realistic)
        start_date='2024-01-01',
        end_date='2024-01-31'
    )
    
    # Save the data
    data_path = 'data/creditcard_sample.csv'
    generator.save_data(sample_data, data_path)
    
    print(f"✓ Generated {len(sample_data)} transaction records")
    print(f"✓ Data saved to {data_path}")
    
    # Step 2: Configure and initialize fraud detector
    print("\n2. Initializing fraud detection system...")
    config = {
        'test_size': 0.2,
        'random_state': 42,
        'scaler': 'robust',
        'sampling_method': 'smote',
        'models': ['logistic', 'random_forest', 'xgboost', 'lightgbm'],
        'cross_val_folds': 5,
        'feature_selection': True,
        'n_features': 20
    }
    
    detector = CreditCardFraudDetector(config)
    print("✓ Fraud detector initialized with custom configuration")
    
    # Step 3: Load and preprocess data
    print("\n3. Loading and preprocessing data...")
    detector.load_data(data_path)
    detector.preprocess_data()
    detector.split_data()
    
    print("✓ Data loaded and preprocessed successfully")
    
    # Step 4: Train fraud detection models
    print("\n4. Training fraud detection models...")
    results = detector.train_models()
    
    print("\n📊 MODEL PERFORMANCE SUMMARY:")
    for model_name, result in results.items():
        metrics = result['metrics']
        print(f"\n{model_name.replace('_', ' ').title()}:")
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall: {metrics['recall']:.4f}")
        print(f"   F1-Score: {metrics['f1_score']:.4f}")
        print(f"   AUC-ROC: {metrics['auc_roc']:.4f}")
        print(f"   AUC-PR: {metrics['auc_pr']:.4f}")
        print(f"   Training Time: {result['training_time']:.2f}s")
    
    # Step 5: Comprehensive evaluation
    print("\n5. Performing comprehensive model evaluation...")
    evaluation = detector.evaluate_models()
    
    # Step 6: Create visualizations
    print("\n6. Creating comprehensive visualizations...")
    detector.create_visualizations()
    print("✓ Visualizations saved to outputs/")
    
    # Step 7: Generate detailed report
    print("\n7. Generating comprehensive analysis report...")
    report = detector.generate_report()
    print("✓ Report saved to outputs/fraud_detection_report.txt")
    
    # Step 8: Save best model
    print("\n8. Saving best performing model...")
    detector.save_model(filepath='models/best_fraud_model.pkl')
    print("✓ Best model saved to models/best_fraud_model.pkl")
    
    # Step 9: Demonstrate real-time prediction
    print("\n9. Demonstrating real-time fraud detection...")
    
    # Generate some new transactions for testing
    real_time_data = generator.generate_real_time_data(n_transactions=50, fraud_ratio=0.1)
    
    # Make predictions
    predictions = detector.predict_fraud(real_time_data.drop('Class', axis=1))
    
    fraud_count = predictions.sum()
    legitimate_count = len(predictions) - fraud_count
    
    print(f"   New transactions analyzed: {len(predictions)}")
    print(f"   Predicted fraudulent: {fraud_count} ({fraud_count/len(predictions)*100:.1f}%)")
    print(f"   Predicted legitimate: {legitimate_count} ({legitimate_count/len(predictions)*100:.1f}%)")
    
    # Step 10: Display key insights
    print("\n10. Key Insights:")
    print("=" * 50)
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['metrics']['f1_score'])
    best_f1 = results[best_model_name]['metrics']['f1_score']
    
    print(f"🏆 Best Performing Model: {best_model_name.replace('_', ' ').title()}")
    print(f"📈 Best F1-Score: {best_f1:.4f}")
    
    # Data statistics
    total_fraud = sample_data['Class'].sum()
    fraud_rate = (total_fraud / len(sample_data)) * 100
    
    print(f"💰 Total Transactions: {len(sample_data):,}")
    print(f"🚨 Fraud Cases: {total_fraud} ({fraud_rate:.3f}%)")
    print(f"✅ Legitimate Cases: {len(sample_data) - total_fraud} ({100-fraud_rate:.3f}%)")
    
    # Model comparison
    print(f"\n📊 Model Comparison (F1-Scores):")
    for model_name, result in sorted(results.items(), key=lambda x: x[1]['metrics']['f1_score'], reverse=True):
        f1_score = result['metrics']['f1_score']
        print(f"   {model_name.replace('_', ' ').title()}: {f1_score:.4f}")
    
    print("\n" + "=" * 70)
    print("FRAUD DETECTION ANALYSIS COMPLETE!")
    print("=" * 70)
    
    print("\n📁 Generated Files:")
    print(f"   📊 Data: {data_path}")
    print("   🤖 Model: models/best_fraud_model.pkl")
    print("   📈 Visualizations: outputs/model_comparison.png")
    print("   📈 Visualizations: outputs/confusion_matrices.png")
    print("   📈 Visualizations: outputs/roc_curves.png")
    print("   📈 Visualizations: outputs/precision_recall_curves.png")
    print("   📊 Report: outputs/fraud_detection_report.txt")
    
    print("\n💡 Next Steps:")
    print("   1. Review visualizations to understand model performance")
    print("   2. Examine the detailed report for insights")
    print("   3. Use the saved model for real-time fraud detection")
    print("   4. Test with your own credit card transaction data")
    print("   5. Fine-tune hyperparameters for better performance")
    print("   6. Deploy the model in a production environment")
    
    print("\n🔧 Production Usage:")
    print("   ```python")
    print("   from src.fraud_detector import CreditCardFraudDetector")
    print("   detector = CreditCardFraudDetector()")
    print("   detector.load_model('models/best_fraud_model.pkl')")
    print("   predictions = detector.predict_fraud(new_transactions)")
    print("   ```")

if __name__ == "__main__":
    main()
