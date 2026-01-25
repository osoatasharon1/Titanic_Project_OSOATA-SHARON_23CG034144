from flask import Flask, render_template, request
import pandas as pd
import joblib

# Load the model and scaler
model = joblib.load('model/titanic_survival_model.pkl')
scaler = joblib.load('model/scaler.pkl')  # only if you used scaling

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    pclass = int(request.form['pclass'])
    age = float(request.form['age'])
    fare = float(request.form['fare'])
    sex = request.form['sex']
    embarked = request.form['embarked']

    # Encode categorical variables
    sex_male = 1 if sex.lower() == 'male' else 0
    embarked_q = 1 if embarked.upper() == 'Q' else 0
    embarked_s = 1 if embarked.upper() == 'S' else 0

    # Create DataFrame
    input_df = pd.DataFrame({
        'Pclass':[pclass],
        'Age':[age],
        'Fare':[fare],
        'Sex_male':[sex_male],
        'Embarked_Q':[embarked_q],
        'Embarked_S':[embarked_s]
    })

    # Scale input if scaler was used
    input_scaled = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(input_scaled)[0]
    result = "Survived ✅" if prediction == 1 else "Did Not Survive ❌"

    return render_template('index.html', prediction=result)

import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
