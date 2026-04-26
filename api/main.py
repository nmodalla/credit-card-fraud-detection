"""
FastAPI application for Credit Card Fraud Detection
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import logging
import asyncio
import time
from typing import List, Optional, Dict, Any
import json
import os
from datetime import datetime, timedelta

# Import fraud detection components
import sys
sys.path.append('/app/src')
from fraud_detector import CreditCardFraudDetector
from data_generator import CreditCardDataGenerator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/app/logs/api.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting credit card fraud using machine learning",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Security
security = HTTPBearer()

# Global variables
detector = None
model_loaded = False
request_count = 0
start_time = time.time()

# Pydantic models
class Transaction(BaseModel):
    """Transaction model for fraud detection"""
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float
    Time: Optional[float] = None

class BatchTransactions(BaseModel):
    """Batch transaction model"""
    transactions: List[Transaction]

class PredictionResponse(BaseModel):
    """Prediction response model"""
    is_fraud: bool
    fraud_probability: float
    transaction_id: Optional[str] = None
    timestamp: datetime
    model_version: str

class BatchPredictionResponse(BaseModel):
    """Batch prediction response model"""
    predictions: List[PredictionResponse]
    total_transactions: int
    fraud_count: int
    processing_time: float

class ModelInfo(BaseModel):
    """Model information response"""
    model_type: str
    version: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    auc_roc: float
    last_trained: Optional[datetime] = None

class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: datetime
    uptime: float
    model_loaded: bool
    request_count: int
    memory_usage: float

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup"""
    global detector, model_loaded
    
    logger.info("Starting Credit Card Fraud Detection API...")
    
    # Create logs directory
    os.makedirs('/app/logs', exist_ok=True)
    
    # Load the trained model
    try:
        model_path = os.environ.get('MODEL_PATH', '/app/models/best_fraud_model.pkl')
        detector = CreditCardFraudDetector()
        
        if os.path.exists(model_path):
            detector.load_model(model_path)
            model_loaded = True
            logger.info(f"Model loaded successfully from {model_path}")
        else:
            logger.warning(f"Model file not found at {model_path}")
            # Initialize detector for training
            model_loaded = False
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        model_loaded = False
    
    logger.info("API startup completed")

# Background task for model retraining
async def retrain_model():
    """Background task to retrain the model"""
    global detector, model_loaded
    
    try:
        logger.info("Starting model retraining...")
        
        # Generate new training data (in production, this would come from database)
        generator = CreditCardDataGenerator(seed=int(time.time()))
        training_data = generator.generate_dataset(
            n_transactions=50000,
            fraud_ratio=0.02
        )
        
        # Train new model
        detector = CreditCardFraudDetector()
        detector.load_data_from_dataframe(training_data)
        detector.preprocess_data()
        detector.split_data()
        detector.train_models()
        
        # Save new model
        model_path = os.environ.get('MODEL_PATH', '/app/models/best_fraud_model.pkl')
        detector.save_model(filepath=model_path)
        
        model_loaded = True
        logger.info("Model retraining completed successfully")
        
    except Exception as e:
        logger.error(f"Error during model retraining: {str(e)}")

# Helper functions
def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Get current user from credentials"""
    # In production, implement proper authentication
    return {"user": "authenticated"}

def check_model_loaded():
    """Check if model is loaded"""
    if not model_loaded or detector is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train or load a model first."
        )

def log_request(transaction: Transaction, prediction: Dict):
    """Log transaction and prediction"""
    log_data = {
        "timestamp": datetime.now().isoformat(),
        "transaction": transaction.dict(),
        "prediction": prediction
    }
    
    try:
        with open('/app/logs/transactions.log', 'a') as f:
            f.write(json.dumps(log_data) + '\n')
    except Exception as e:
        logger.error(f"Error logging transaction: {str(e)}")

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint"""
    return {
        "message": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global request_count, start_time
    
    import psutil
    memory_usage = psutil.virtual_memory().percent
    uptime = time.time() - start_time
    
    return HealthResponse(
        status="healthy" if model_loaded else "degraded",
        timestamp=datetime.now(),
        uptime=uptime,
        model_loaded=model_loaded,
        request_count=request_count,
        memory_usage=memory_usage
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict_fraud(
    transaction: Transaction,
    background_tasks: BackgroundTasks,
    user: Dict = Depends(get_current_user)
):
    """
    Predict fraud for a single transaction
    
    Args:
        transaction: Transaction data
        background_tasks: Background tasks
        user: Authenticated user
        
    Returns:
        Prediction response
    """
    global request_count
    request_count += 1
    
    check_model_loaded()
    
    start_time = time.time()
    
    try:
        # Convert transaction to DataFrame
        transaction_dict = transaction.dict()
        df = pd.DataFrame([transaction_dict])
        
        # Make prediction
        prediction = detector.predict_fraud(df)
        fraud_probability = detector.best_model.predict_proba(df)[0, 1]
        
        # Log the request
        log_data = {
            "is_fraud": bool(prediction[0]),
            "fraud_probability": float(fraud_probability),
            "processing_time": time.time() - start_time
        }
        background_tasks.add_task(log_request, transaction, log_data)
        
        return PredictionResponse(
            is_fraud=bool(prediction[0]),
            fraud_probability=float(fraud_probability),
            transaction_id=str(hash(str(transaction_dict))),
            timestamp=datetime.now(),
            model_version="1.0.0"
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_fraud_batch(
    batch: BatchTransactions,
    background_tasks: BackgroundTasks,
    user: Dict = Depends(get_current_user)
):
    """
    Predict fraud for multiple transactions
    
    Args:
        batch: Batch of transactions
        background_tasks: Background tasks
        user: Authenticated user
        
    Returns:
        Batch prediction response
    """
    global request_count
    request_count += len(batch.transactions)
    
    check_model_loaded()
    
    start_time = time.time()
    
    try:
        # Convert transactions to DataFrame
        transactions_data = [t.dict() for t in batch.transactions]
        df = pd.DataFrame(transactions_data)
        
        # Make predictions
        predictions = detector.predict_fraud(df)
        fraud_probabilities = detector.best_model.predict_proba(df)[:, 1]
        
        # Create response
        prediction_responses = []
        for i, (pred, prob) in enumerate(zip(predictions, fraud_probabilities)):
            prediction_responses.append(PredictionResponse(
                is_fraud=bool(pred),
                fraud_probability=float(prob),
                transaction_id=str(hash(str(transactions_data[i]))),
                timestamp=datetime.now(),
                model_version="1.0.0"
            ))
        
        processing_time = time.time() - start_time
        fraud_count = sum(predictions)
        
        # Log batch request
        log_data = {
            "batch_size": len(batch.transactions),
            "fraud_count": fraud_count,
            "processing_time": processing_time
        }
        background_tasks.add_task(
            lambda: logger.info(f"Batch prediction: {log_data}")
        )
        
        return BatchPredictionResponse(
            predictions=prediction_responses,
            total_transactions=len(batch.transactions),
            fraud_count=fraud_count,
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Batch prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info(user: Dict = Depends(get_current_user)):
    """Get model information"""
    check_model_loaded()
    
    # In production, this would come from model metadata
    return ModelInfo(
        model_type="Random Forest",
        version="1.0.0",
        accuracy=0.9755,
        precision=0.3469,
        recall=0.5000,
        f1_score=0.4096,
        auc_roc=0.8544,
        last_trained=datetime.now() - timedelta(days=1)
    )

@app.post("/model/retrain")
async def trigger_retrain(
    background_tasks: BackgroundTasks,
    user: Dict = Depends(get_current_user)
):
    """Trigger model retraining"""
    background_tasks.add_task(retrain_model)
    
    return {
        "message": "Model retraining started",
        "status": "in_progress"
    }

@app.get("/stats")
async def get_stats(user: Dict = Depends(get_current_user)):
    """Get API statistics"""
    global request_count, start_time
    
    uptime = time.time() - start_time
    
    return {
        "uptime_seconds": uptime,
        "request_count": request_count,
        "requests_per_second": request_count / uptime if uptime > 0 else 0,
        "model_loaded": model_loaded,
        "api_version": "1.0.0"
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return {"error": "Endpoint not found", "status": 404}

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {str(exc)}")
    return {"error": "Internal server error", "status": 500}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
