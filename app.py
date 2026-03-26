from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import os

# Create Flask app
app = Flask(__name__)

# Load trained model and mappings with error handling
try:
    model = joblib.load("car_price_model.pkl")
    mappings = joblib.load("mappings.pkl")
except FileNotFoundError as e:
    print(f"Error: Model or mappings file not found - {e}")
    model = None
    mappings = {}


# Home page
@app.route('/')
def home():
    """Display home page with prediction form"""
    return render_template('index.html', mappings=mappings)


# Prediction endpoint
@app.route('/predict', methods=['POST'])
def predict():
    """Make price prediction based on form input"""
    try:
        # Extract and validate form inputs
        form_data = {
            'model': int(request.form.get('Model', 0)),
            'km_driven': int(request.form.get('Kilometers Driven', 0)),
            'year': int(request.form.get('Year', 0)),
            'owner': int(request.form.get('Owner', 0)),
            'fuel_type': int(request.form.get('Fuel Type', 0)),
            'transmission': int(request.form.get('Transmission', 0)),
            'insurance': int(request.form.get('Insurance', 0)),
            'condition': float(request.form.get('Car Condition', 0.0))
        }

        # Validate model is loaded
        if model is None:
            return render_template(
                'result.html',
                prediction=None,
                error="Model not loaded. Please ensure car_price_model.pkl exists."
            )

        # Create input array for prediction
        input_data = np.array([[
            form_data['model'],
            form_data['km_driven'],
            form_data['year'],
            form_data['owner'],
            form_data['fuel_type'],
            form_data['transmission'],
            form_data['insurance'],
            form_data['condition']
        ]])

        # Make prediction
        prediction = model.predict(input_data)
        result = round(float(prediction[0]), 2)

        return render_template(
            'result.html',
            prediction=result,
            error=None
        )

    except ValueError as e:
        return render_template(
            'result.html',
            prediction=None,
            error=f"Invalid input: {str(e)}"
        )
    except Exception as e:
        return render_template(
            'result.html',
            prediction=None,
            error=f"Prediction error: {str(e)}"
        )


# Run server
if __name__ == '__main__':
    app.run(debug=True, host='localhost', port=5000)