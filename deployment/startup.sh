#!/bin/bash

# Startup script for Credit Card Fraud Detection API

set -e

echo "🚀 Starting Credit Card Fraud Detection API..."

# Create necessary directories
mkdir -p /app/logs
mkdir -p /app/models

# Wait for dependencies
echo "⏳ Waiting for database connection..."
while ! nc -z postgres 5432; do
    sleep 1
done
echo "✅ Database is ready"

echo "⏳ Waiting for Redis..."
while ! nc -z redis 6379; do
    sleep 1
done
echo "✅ Redis is ready"

# Check if model exists, if not train a basic one
if [ ! -f "/app/models/best_fraud_model.pkl" ]; then
    echo "🤖 No model found, training basic model..."
    python -c "
import sys
sys.path.append('/app/src')
from data_generator import CreditCardDataGenerator
from fraud_detector import CreditCardFraudDetector

# Generate training data
generator = CreditCardDataGenerator(seed=42)
data = generator.generate_dataset(n_transactions=10000, fraud_ratio=0.02)

# Train model
detector = CreditCardFraudDetector()
detector.load_data_from_dataframe(data)
detector.preprocess_data()
detector.split_data()

# Train with fast model
config = detector.config
config['models'] = ['logistic']
detector.train_models()

# Save model
detector.save_model('/app/models/best_fraud_model.pkl')
print('✅ Basic model trained and saved')
"
fi

# Run database migrations if needed
echo "🗄️ Running database migrations..."
python -c "
import psycopg2
import os

try:
    conn = psycopg2.connect(
        host='postgres',
        database='fraud_detection',
        user='postgres',
        password='password'
    )
    cur = conn.cursor()
    
    # Create tables if they don't exist
    cur.execute('''
        CREATE TABLE IF NOT EXISTS transactions (
            id SERIAL PRIMARY KEY,
            transaction_data JSONB,
            prediction_result JSONB,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_fraud BOOLEAN
        )
    ''')
    
    cur.execute('''
        CREATE TABLE IF NOT EXISTS model_performance (
            id SERIAL PRIMARY KEY,
            model_version VARCHAR(50),
            accuracy FLOAT,
            precision FLOAT,
            recall FLOAT,
            f1_score FLOAT,
            auc_roc FLOAT,
            trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    print('✅ Database migrations completed')
    
except Exception as e:
    print(f'❌ Database migration error: {e}')
finally:
    if 'conn' in locals():
        conn.close()
"

# Start the API server
echo "🌐 Starting FastAPI server..."
exec gunicorn api.main:app \
    --workers 4 \
    --worker-class uvicorn.workers.UvicornWorker \
    --bind 0.0.0.0:8000 \
    --access-logfile - \
    --error-logfile - \
    --log-level info \
    --timeout 120 \
    --keep-alive 2 \
    --max-requests 1000 \
    --max-requests-jitter 100
