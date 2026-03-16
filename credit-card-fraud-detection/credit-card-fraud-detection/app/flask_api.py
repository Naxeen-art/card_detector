from flask import Flask, request, jsonify, render_template
import pandas as pd
import numpy as np
import joblib
import sys
import os

# Add src to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.prediction import FraudPredictor
from src.data_preprocessing import DataPreprocessor

app = Flask(__name__)

# Initialize predictor
predictor = FraudPredictor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get transaction data from request
        data = request.get_json()
        
        # Make prediction
        prediction = predictor.predict(data)
        
        # Generate alert if needed
        alert = predictor.generate_alert(prediction, data)
        
        response = {
            'status': 'success',
            'prediction': prediction,
            'alert': alert
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    try:
        # Get CSV file
        file = request.files['file']
        df = pd.read_csv(file)
        
        # Make predictions
        results = predictor.predict_batch(df)
        
        # Convert to JSON
        results_json = results.to_dict(orient='records')
        
        return jsonify({
            'status': 'success',
            'predictions': results_json
        })
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)