from flask import Flask,render_template,request
import joblib
import numpy as np
from config.paths_config import *
import os

app = Flask(__name__)


model_path = MODEL_PATH
scaler_path = SCALER_PATH
processed_path = OUTPUT_PATH

# Load model, scaler, and encoders

model = joblib.load(model_path)
scaler = joblib.load(scaler_path)

# Load label encoders
## ** keep the human-readable labels (Low, Moderate, High) for the user interface, and send the encoded integer values to your backend when the form is submitted

label_encoders = {}
categorical_selected = ["Treatment_Type", "Survival_5_years", "Alcohol_Consumption", 
            "Physical_Activity", "Urban_or_Rural", "Diabetes"]

for col in categorical_selected:
    label_encoders[col] = joblib.load(os.path.join(processed_path, f"{col}_label_encoder.pkl"))

@app.route('/')
def home():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=["POST"])
def predict():
    try:  
        # Collect inputs
        treatment = request.form['Treatment_Type']  # 'Low', 'Moderate', or 'High'
        survival = request.form['Survival_5_years']
        alcohol = request.form['Alcohol_Consumption']
        activity = request.form['Physical_Activity']
        urban_rural = request.form['Urban_or_Rural']
        diabetes = request.form['Diabetes']
        tumor_size = float(request.form['Tumor_Size_mm'])
        incidence_rate = float(request.form['Incidence_Rate_per_100K'])
        healthcare_costs = float(request.form['Healthcare_Costs'])

        # Encode categorical inputs
        treatment_enc = label_encoders["Treatment_Type"].transform([treatment])[0]
        survival_enc = label_encoders["Survival_5_years"].transform([survival])[0]
        alcohol_enc = label_encoders["Alcohol_Consumption"].transform([alcohol])[0]
        activity_enc = label_encoders["Physical_Activity"].transform([activity])[0]
        urban_rural_enc = label_encoders["Urban_or_Rural"].transform([urban_rural])[0]
        diabetes_enc = label_encoders["Diabetes"].transform([diabetes])[0]

        # Build feature array (ensure correct order as used in training)
        features = np.array([[treatment_enc, survival_enc, alcohol_enc, activity_enc,
                              urban_rural_enc, diabetes_enc, tumor_size,
                              incidence_rate, healthcare_costs]])
        
        # Scale numeric features
        features_scaled = scaler.transform(features)

        # predict
        prediction = model.predict(features_scaled)[0]

        return render_template("index.html", prediction=prediction)
    
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True, host= "0.0.0.0", port=5000)