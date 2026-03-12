from flask import Flask, render_template, request
import joblib
import pandas as pd

# Load top features
importance_df = pd.read_csv("feature_importance.csv")
# Clean up feature names and get top 5
importance_df['feature'] = importance_df['feature'].apply(lambda x: x.replace('remainder__', '').replace('cat__', ''))
top_features = importance_df.head(5)

# Initialize Flask app
app = Flask(__name__)

# Load trained model pipeline
model = joblib.load("model/churn_pipeline.pkl")

@app.route("/")
def home():
    return render_template(
        "index.html",
        form_data={},  # prevents Jinja error
        prediction=None,
        probability=None,
        risk=None,
        features=None
    )

@app.route("/predict", methods=["POST"])
def predict():
    # Collect input data from form
    data = {
        "gender": request.form["gender"],
        "SeniorCitizen": int(request.form["senior"]),
        "Partner": request.form["partner"],
        "Dependents": request.form["dependents"],
        "tenure": float(request.form["tenure"]),
        "PhoneService": request.form["phone"],
        "MultipleLines": request.form["multiple"],
        "InternetService": request.form["internet"],
        "OnlineSecurity": request.form["security"],
        "OnlineBackup": request.form["backup"],
        "DeviceProtection": request.form["protection"],
        "TechSupport": request.form["support"],
        "StreamingTV": request.form["tv"],
        "StreamingMovies": request.form["movies"],
        "Contract": request.form["contract"],
        "PaperlessBilling": request.form["billing"],
        "PaymentMethod": request.form["payment"],
        "MonthlyCharges": float(request.form["monthly"]),
        "TotalCharges": float(request.form["total"])
    }
    
    df = pd.DataFrame([data])
    
    # Make prediction
    prediction = model.predict(df)[0]
    probability = float(model.predict_proba(df)[0][1])
    
    # Determine risk
    if probability > 0.7:
        risk = "High"
    elif probability > 0.4:
        risk = "Medium"
    else:
        risk = "Low"
    
    # Clean up feature names for display and convert to percentage
    features_display = []
    for _, row in top_features.iterrows():
        # Extract just the feature name without prefixes and values in parentheses
        feature_name = row['feature']
        if '_' in feature_name:
            # Split by underscore and take the first part for main feature name
            feature_name = feature_name.split('_')[0]
        feature_name = feature_name.replace('remainder__', '').replace('cat__', '')
        
        # Convert importance to percentage
        importance_pct = round(row['importance'] * 100, 2)
        features_display.append([feature_name, importance_pct])
    
    return render_template(
        "index.html",
        prediction="Customer likely to churn" if prediction == 1 else "Customer likely to stay",
        churn=prediction,
        probability=round(probability * 100, 2),
        risk=risk,
        features=features_display,  # Pass cleaned features with percentages
        form_data=data  # Pass back form data for retention
    )

if __name__ == "__main__":
    app.run(debug=True)