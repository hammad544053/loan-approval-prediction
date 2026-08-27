from flask import Flask, render_template, request, jsonify
import joblib
import pickle
import numpy as np
import pandas as pd
import json

app = Flask(__name__)

# Load the trained model
model = joblib.load('loan_approval_model.pkl')

# Load feature names and label mapping
with open('feature_names.json', 'r') as f:
    feature_names = json.load(f)

with open('label_mapping.json', 'r') as f:
    label_mapping = json.load(f)

# Reverse label mapping for display
reverse_label_mapping = {v: k for k, v in label_mapping.items()}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        gender = int(request.form['gender'])
        married = int(request.form['married'])
        dependents = int(request.form['dependents'])
        education = int(request.form['education'])
        self_employed = int(request.form['self_employed'])
        applicant_income = float(request.form['applicant_income'])
        coapplicant_income = float(request.form['coapplicant_income'])
        loan_amount = float(request.form['loan_amount'])
        loan_term = float(request.form['loan_term'])
        credit_history = float(request.form['credit_history'])
        property_area = int(request.form['property_area'])

        # Create feature array
        features = np.array([[
            gender, married, dependents, education, self_employed,
            applicant_income, coapplicant_income, loan_amount,
            loan_term, credit_history, property_area
        ]])

        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        # Get prediction label
        prediction_label = reverse_label_mapping.get(prediction, "Unknown")

        # Prepare response
        result = {
            'prediction': prediction_label,
            'prediction_code': int(prediction),
            'approval_probability': float(probability[1] * 100),
            'rejection_probability': float(probability[0] * 100),
            'confidence': 'High' if max(probability) > 0.8 else 'Medium' if max(probability) > 0.6 else 'Low'
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('result.html',
                               error=f"Error in prediction: {str(e)}")


@app.route('/predict_api', methods=['POST'])
def predict_api():
    try:
        data = request.get_json()

        # Extract features
        features = np.array([[
            data['gender'], data['married'], data['dependents'],
            data['education'], data['self_employed'], data['applicant_income'],
            data['coapplicant_income'], data['loan_amount'], data['loan_term'],
            data['credit_history'], data['property_area']
        ]])

        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        return jsonify({
            'prediction': reverse_label_mapping.get(prediction, "Unknown"),
            'prediction_code': int(prediction),
            'approval_probability': float(probability[1] * 100),
            'rejection_probability': float(probability[0] * 100),
            'success': True
        })

    except Exception as e:
        return jsonify({'error': str(e), 'success': False})


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)