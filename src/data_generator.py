"""
Credit Card Fraud Data Generator

This module generates realistic sample credit card transaction data for testing
and demonstration of fraud detection models.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from typing import Tuple, Dict, List
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

class CreditCardDataGenerator:
    """
    Generate realistic credit card transaction data with fraud patterns
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize the data generator
        
        Args:
            seed: Random seed for reproducibility
        """
        np.random.seed(seed)
        random.seed(seed)
        
        # Transaction patterns
        self.normal_amount_range = (1, 1000)
        self.fraud_amount_range = (10, 2000)
        self.merchant_categories = [
            'Retail', 'Restaurant', 'Gas Station', 'Online Shopping', 
            'Entertainment', 'Travel', 'Grocery', 'Healthcare',
            'Education', 'Utilities', 'Subscription', 'ATM Withdrawal'
        ]
        
        # Geographic regions (simplified)
        self.regions = ['North', 'South', 'East', 'West', 'Central']
        
        # Time patterns
        self.business_hours = range(8, 18)  # 8 AM to 6 PM
        self.weekend_hours = range(10, 22)  # 10 AM to 10 PM
        
    def generate_normal_transaction(self, base_time: datetime) -> Dict:
        """
        Generate a normal (legitimate) transaction
        
        Args:
            base_time: Base datetime for the transaction
            
        Returns:
            Dictionary representing a normal transaction
        """
        # Amount (log-normal distribution for realistic spending)
        amount = np.random.lognormal(mean=3, sigma=1)
        amount = np.clip(amount, self.normal_amount_range[0], self.normal_amount_range[1])
        
        # Merchant category
        merchant = random.choice(self.merchant_categories)
        
        # Region
        region = random.choice(self.regions)
        
        # Time (normal transactions have realistic time patterns)
        hour = base_time.hour
        if base_time.weekday() < 5:  # Weekday
            if hour not in self.business_hours:
                # More likely during business hours
                if np.random.random() < 0.7:
                    hour = random.choice(self.business_hours)
        else:  # Weekend
            if hour not in self.weekend_hours:
                if np.random.random() < 0.6:
                    hour = random.choice(self.weekend_hours)
        
        transaction_time = base_time.replace(hour=hour, 
                                            minute=random.randint(0, 59),
                                            second=random.randint(0, 59))
        
        return {
            'Time': transaction_time,
            'Amount': amount,
            'Merchant_Category': merchant,
            'Region': region,
            'Hour': hour,
            'Day_of_Week': transaction_time.weekday(),
            'Is_Weekend': 1 if transaction_time.weekday() >= 5 else 0,
            'Class': 0  # Normal transaction
        }
    
    def generate_fraud_transaction(self, base_time: datetime, fraud_type: str = None) -> Dict:
        """
        Generate a fraudulent transaction with realistic patterns
        
        Args:
            base_time: Base datetime for the transaction
            fraud_type: Type of fraud to simulate
            
        Returns:
            Dictionary representing a fraudulent transaction
        """
        fraud_types = ['high_amount', 'unusual_time', 'rapid_sequence', 'unusual_location']
        if fraud_type is None:
            fraud_type = random.choice(fraud_types)
        
        # Amount (fraudulent transactions often have higher amounts)
        if fraud_type == 'high_amount':
            amount = np.random.uniform(self.fraud_amount_range[0], self.fraud_amount_range[1])
        else:
            amount = np.random.lognormal(mean=4, sigma=1.5)
            amount = np.clip(amount, self.fraud_amount_range[0], self.fraud_amount_range[1])
        
        # Merchant category (fraud often occurs in certain categories)
        high_risk_categories = ['Online Shopping', 'Travel', 'Electronics', 'ATM Withdrawal']
        if fraud_type in ['high_amount', 'unusual_location']:
            merchant = random.choice(high_risk_categories)
        else:
            merchant = random.choice(self.merchant_categories)
        
        # Region (unusual location for fraud)
        if fraud_type == 'unusual_location':
            # Choose a different region than typical
            region = random.choice(self.regions)
        else:
            region = random.choice(self.regions)
        
        # Time patterns for fraud
        if fraud_type == 'unusual_time':
            # Fraud often occurs at odd hours
            hour = random.choice([0, 1, 2, 3, 4, 5, 23, 22, 21])
        elif fraud_type == 'rapid_sequence':
            # Multiple transactions in quick succession
            hour = base_time.hour
        else:
            hour = random.randint(0, 23)
        
        transaction_time = base_time.replace(hour=hour,
                                            minute=random.randint(0, 59),
                                            second=random.randint(0, 59))
        
        return {
            'Time': transaction_time,
            'Amount': amount,
            'Merchant_Category': merchant,
            'Region': region,
            'Hour': hour,
            'Day_of_Week': transaction_time.weekday(),
            'Is_Weekend': 1 if transaction_time.weekday() >= 5 else 0,
            'Fraud_Type': fraud_type,
            'Class': 1  # Fraudulent transaction
        }
    
    def generate_transaction_features(self, transactions: List[Dict]) -> pd.DataFrame:
        """
        Generate engineered features from transactions
        
        Args:
            transactions: List of transaction dictionaries
            
        Returns:
            DataFrame with engineered features
        """
        df = pd.DataFrame(transactions)
        
        # Sort by time
        df = df.sort_values('Time').reset_index(drop=True)
        
        # Time-based features
        df['Time_Seconds'] = (df['Time'] - df['Time'].min()).dt.total_seconds()
        
        # Amount-based features
        df['Amount_Log'] = np.log1p(df['Amount'])
        
        # Rolling statistics (simulate real-time features)
        df['Amount_Rolling_Mean_3'] = df['Amount'].rolling(window=3, min_periods=1).mean()
        df['Amount_Rolling_Std_3'] = df['Amount'].rolling(window=3, min_periods=1).std()
        
        # Time since last transaction
        df['Time_Delta'] = df['Time'].diff().dt.total_seconds().fillna(0)
        
        # Frequency features
        df['Transactions_Hour'] = df.groupby(df['Time'].dt.hour).cumcount() + 1
        
        # One-hot encode categorical variables
        df = pd.get_dummies(df, columns=['Merchant_Category', 'Region'], prefix=['MC', 'R'])
        
        return df
    
    def generate_pca_features(self, df: pd.DataFrame, n_components: int = 28) -> pd.DataFrame:
        """
        Generate PCA features similar to the real credit card dataset
        
        Args:
            df: DataFrame with transaction data
            n_components: Number of PCA components to generate
            
        Returns:
            DataFrame with PCA features
        """
        # Select numeric features for PCA
        numeric_features = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove target and time columns
        exclude_cols = ['Class', 'Time', 'Time_Seconds', 'Fraud_Type']
        features_for_pca = [col for col in numeric_features if col not in exclude_cols]
        
        if len(features_for_pca) == 0:
            return df
        
        # Standardize features
        scaler = StandardScaler()
        # Handle NaN values by filling with median
        feature_data = df[features_for_pca].fillna(df[features_for_pca].median())
        scaled_features = scaler.fit_transform(feature_data)
        
        # Apply PCA
        pca = PCA(n_components=min(n_components, len(features_for_pca)))
        pca_features = pca.fit_transform(scaled_features)
        
        # Create PCA column names
        pca_columns = [f'V{i+1}' for i in range(pca_features.shape[1])]
        pca_df = pd.DataFrame(pca_features, columns=pca_columns)
        
        # Combine with original data
        result_df = df.copy()
        result_df[pca_columns] = pca_df
        
        return result_df
    
    def generate_dataset(self, 
                        n_transactions: int = 10000,
                        fraud_ratio: float = 0.0172,  # Real credit card fraud ratio
                        start_date: str = '2024-01-01',
                        end_date: str = '2024-01-31') -> pd.DataFrame:
        """
        Generate a complete credit card transaction dataset
        
        Args:
            n_transactions: Total number of transactions
            fraud_ratio: Ratio of fraudulent transactions
            start_date: Start date for transactions
            end_date: End date for transactions
            
        Returns:
            Complete dataset with fraud labels
        """
        print(f"Generating {n_transactions} transactions with {fraud_ratio*100:.2f}% fraud rate...")
        
        # Calculate number of fraud transactions
        n_fraud = int(n_transactions * fraud_ratio)
        n_normal = n_transactions - n_fraud
        
        # Generate time range
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        time_range = (end_dt - start_dt).total_seconds()
        
        transactions = []
        
        # Generate normal transactions
        print("Generating normal transactions...")
        for i in range(n_normal):
            # Random time within range
            random_seconds = np.random.uniform(0, time_range)
            transaction_time = start_dt + timedelta(seconds=random_seconds)
            
            transaction = self.generate_normal_transaction(transaction_time)
            transactions.append(transaction)
        
        # Generate fraud transactions
        print("Generating fraud transactions...")
        for i in range(n_fraud):
            # Random time within range
            random_seconds = np.random.uniform(0, time_range)
            transaction_time = start_dt + timedelta(seconds=random_seconds)
            
            transaction = self.generate_fraud_transaction(transaction_time)
            transactions.append(transaction)
        
        # Generate features
        print("Engineering features...")
        df = self.generate_transaction_features(transactions)
        
        # Generate PCA features
        df = self.generate_pca_features(df)
        
        # Final cleanup
        # Keep only V1-V28, Amount, Time, and Class (similar to real dataset)
        v_columns = [col for col in df.columns if col.startswith('V')]
        final_columns = ['Time'] + v_columns + ['Amount', 'Class']
        
        # Ensure we have the required columns
        available_columns = [col for col in final_columns if col in df.columns]
        final_df = df[available_columns].copy()
        
        # Add Time in seconds (similar to real dataset)
        if 'Time' in final_df.columns:
            final_df['Time'] = (final_df['Time'] - final_df['Time'].min()).dt.total_seconds()
        
        # Sort by Time
        final_df = final_df.sort_values('Time').reset_index(drop=True)
        
        print(f"Generated dataset: {final_df.shape[0]} transactions")
        print(f"Fraud cases: {final_df['Class'].sum()} ({final_df['Class'].mean()*100:.3f}%)")
        print(f"Normal cases: {len(final_df) - final_df['Class'].sum()} ({(1-final_df['Class'].mean())*100:.3f}%)")
        
        return final_df
    
    def save_data(self, df: pd.DataFrame, filename: str = 'data/creditcard_sample.csv'):
        """
        Save generated data to CSV file
        
        Args:
            df: DataFrame to save
            filename: Output filename
        """
        df.to_csv(filename, index=False)
        print(f"Data saved to {filename}")
    
    def generate_real_time_data(self, 
                               n_transactions: int = 100,
                               fraud_ratio: float = 0.05) -> pd.DataFrame:
        """
        Generate real-time transaction data for testing fraud detection systems
        
        Args:
            n_transactions: Number of transactions to generate
            fraud_ratio: Ratio of fraudulent transactions
            
        Returns:
            Real-time transaction dataset
        """
        current_time = datetime.now()
        transactions = []
        
        n_fraud = int(n_transactions * fraud_ratio)
        n_normal = n_transactions - n_fraud
        
        # Generate normal transactions
        for i in range(n_normal):
            # Recent transactions (last 24 hours)
            hours_ago = np.random.uniform(0, 24)
            transaction_time = current_time - timedelta(hours=hours_ago)
            
            transaction = self.generate_normal_transaction(transaction_time)
            transactions.append(transaction)
        
        # Generate fraud transactions
        for i in range(n_fraud):
            hours_ago = np.random.uniform(0, 24)
            transaction_time = current_time - timedelta(hours=hours_ago)
            
            transaction = self.generate_fraud_transaction(transaction_time)
            transactions.append(transaction)
        
        # Generate features
        df = self.generate_transaction_features(transactions)
        df = self.generate_pca_features(df)
        
        # Keep relevant columns
        v_columns = [col for col in df.columns if col.startswith('V')]
        columns = ['Time'] + v_columns + ['Amount', 'Class']
        available_columns = [col for col in columns if col in df.columns]
        
        return df[available_columns].sort_values('Time').reset_index(drop=True)

if __name__ == "__main__":
    # Generate sample data
    generator = CreditCardDataGenerator(seed=42)
    
    # Generate 10,000 transactions with realistic fraud ratio
    sample_data = generator.generate_dataset(
        n_transactions=10000,
        fraud_ratio=0.0172,  # ~1.72% fraud rate (realistic)
        start_date='2024-01-01',
        end_date='2024-01-31'
    )
    
    # Save the data
    generator.save_data(sample_data, '../data/creditcard_sample.csv')
    
    print("\nSample data preview:")
    print(sample_data.head())
    print(f"\nData shape: {sample_data.shape}")
    print(f"Columns: {list(sample_data.columns)}")
    print(f"Date range: {sample_data['Time'].min():.0f} to {sample_data['Time'].max():.0f} seconds")
