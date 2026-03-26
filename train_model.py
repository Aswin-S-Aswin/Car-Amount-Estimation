"""Car Price Prediction Model Training Script

This script trains a Random Forest model to predict car selling prices based on features like
model, kilometers driven, year, owner type, fuel type, transmission, insurance, and condition.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sys


def load_and_prepare_data(filepath):
    """Load CSV and prepare data for training"""
    try:
        data = pd.read_csv(filepath)
        print(f"✅ Dataset loaded successfully! Shape: {data.shape}")
        return data
    except FileNotFoundError:
        print(f"❌ Error: File '{filepath}' not found!")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        sys.exit(1)


def encode_categorical_columns(data, columns):
    """Encode categorical columns and return mappings"""
    mappings = {}
    print("\n===== CATEGORY MAPPINGS =====")

    for col in columns:
        if col not in data.columns:
            print(f"⚠️  Warning: Column '{col}' not found in dataset")
            continue

        data[col] = data[col].astype('category')
        
        # Create mapping
        mapping = dict(enumerate(data[col].cat.categories))
        mappings[col] = mapping
        
        print(f"\n📊 Mapping for '{col}':")
        for code, category in mapping.items():
            print(f"  {code}: {category}")
        
        # Convert to numeric codes
        data[col] = data[col].cat.codes
    
    return data, mappings


def process_insurance_column(data):
    """Convert Insurance column to binary values"""
    data['Insurance'] = data['Insurance'].apply(
        lambda x: 0 if x == 'Expired' else 1
    )
    return data


def train_model(X_train, y_train):
    """Train Random Forest regression model"""
    print("\n🤖 Training Random Forest model...")
    
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("✅ Model training completed!")
    
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model performance on test set"""
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)
    
    print("\n===== MODEL PERFORMANCE =====")
    print(f"Mean Absolute Error (MAE):  ₹ {mae:,.2f}")
    print(f"Mean Squared Error (MSE):   {mse:,.2f}")
    print(f"Root Mean Squared Error:    ₹ {rmse:,.2f}")
    print(f"R² Score:                   {r2:.4f}")
    
    print("\n📈 Feature Importance:")
    feature_names = ['Model', 'Kilometers Driven', 'Year', 'Owner', 
                     'Fuel Type', 'Transmission', 'Insurance', 'Car Condition']
    importances = model.feature_importances_
    for name, importance in sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True):
        print(f"  {name:.<30} {importance:.4f}")


def save_model_and_mappings(model, mappings):
    """Save trained model and category mappings"""
    try:
        joblib.dump(model, "car_price_model.pkl")
        print("\n✅ Model saved as 'car_price_model.pkl'")
        
        joblib.dump(mappings, "mappings.pkl")
        print("✅ Mappings saved as 'mappings.pkl'")
    except Exception as e:
        print(f"❌ Error saving files: {str(e)}")
        sys.exit(1)


def main():
    """Main training pipeline"""
    print("\n" + "="*50)
    print("🚗 CAR PRICE PREDICTION MODEL TRAINING")
    print("="*50)
    
    # Load data
    data = load_and_prepare_data("car_data.csv")
    
    # Define categorical columns
    categorical_columns = ['Model', 'Owner', 'Fuel Type', 'Transmission']
    
    # Encode categorical columns
    data, mappings = encode_categorical_columns(data, categorical_columns)
    
    # Process insurance column
    data = process_insurance_column(data)
    
    # Define features and target
    feature_columns = ['Model', 'Kilometers Driven', 'Year', 'Owner', 
                       'Fuel Type', 'Transmission', 'Insurance', 'Car Condition']
    
    X = data[feature_columns]
    y = data['Selling Price']
    
    print(f"\n📊 Training set size: {len(X)} records")
    print(f"📊 Features: {', '.join(feature_columns)}")
    print(f"📊 Target: Selling Price")
    
    # Split data
    print("\n✂️  Splitting data (80% train, 20% test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    
    # Train model
    model = train_model(X_train, y_train)
    
    # Evaluate model
    evaluate_model(model, X_test, y_test)
    
    # Save model and mappings
    save_model_and_mappings(model, mappings)
    
    print("\n" + "="*50)
    print("🎉 Training pipeline completed successfully!")
    print("="*50 + "\n")


if __name__ == '__main__':
    main()