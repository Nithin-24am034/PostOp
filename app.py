import streamlit as st
import requests

# -------------------------------------------------------------
# Configuration
# -------------------------------------------------------------
API_KEY = "yHs2pfLCNVo4ZywIVjtCWCxyfNRP_q9iVKBFEDuPbUMh"
ENDPOINT_URL = "https://us-south.ml.cloud.ibm.com/ml/v4/deployments/019f5159-25f2-7065-af38-73e302bf64eb/predictions?version=2021-05-01"

# -------------------------------------------------------------
# Helper Function: Get IAM Token
# -------------------------------------------------------------
def get_iam_token(api_key):
    try:
        response = requests.post(
            "https://iam.cloud.ibm.com/identity/token",
            data={"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": api_key},
            headers={"Accept": "application/json"}
        )
        return response.json()["access_token"]
    except Exception as e:
        st.error(f"Authentication failed: {e}")
        return None

# -------------------------------------------------------------
# UI Layout
# -------------------------------------------------------------
st.set_page_config(page_title="Post-Op Patient Triage", page_icon="🏥", layout="centered")

st.title("🏥 Post-Operative Care Navigator")
st.markdown("Enter patient metrics below to evaluate post-op readmission risk.")

st.divider()

# Input fields grouped for layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Patient Age", min_value=1, max_value=120, value=50)
    surgery_type = st.selectbox("Surgery Type", ["Cardiac", "Abdominal", "General", "Orthopedic"])
    day_post_op = st.slider("Days Post Operation", min_value=1, max_value=30, value=5)
    temperature_f = st.number_input("Temperature (°F)", min_value=95.0, max_value=106.0, value=98.6, step=0.1)
    resting_heart_rate = st.number_input("Resting Heart Rate (BPM)", min_value=40, max_value=200, value=75)

with col2:
    pain_score = st.slider("Pain Score (1-10)", min_value=1, max_value=10, value=3)
    incision_redness = st.slider("Incision Redness (0-3 Scale)", min_value=0, max_value=3, value=0)
    wound_drainage = st.slider("Wound Drainage (0-3 Scale)", min_value=0, max_value=3, value=0)
    mobility_level = st.selectbox("Mobility Level", [0, 1, 2, 3], index=2, help="0: Immobile, 3: Fully Mobile")
    appetite_normal = st.radio("Is Appetite Normal?", options=["Yes", "No"], index=0)

# Convert categorical values back to numerical format matching your CSV setup
appetite_encoded = 1 if appetite_normal == "Yes" else 0

st.divider()

# -------------------------------------------------------------
# Inference Trigger
# -------------------------------------------------------------
if st.button("Evaluate Patient Status", type="primary", use_container_width=True):
    with st.spinner("Analyzing metrics with watsonx.ai model..."):
        # 1. Fetch token
        token = get_iam_token(API_KEY)
        
        if token:
            # 2. Build the payload matching the AutoAI requirements
            payload = {
                "input_data": [{
                    "fields": [
                        "day_post_op", "age", "surgery_type", "temperature_f", "pain_score", 
                        "incision_redness", "wound_drainage", "mobility_level", "resting_heart_rate", "appetite_normal"
                    ],
                    "values": [[
                        day_post_op, age, surgery_type, temperature_f, pain_score, 
                        incision_redness, wound_drainage, mobility_level, resting_heart_rate, appetite_encoded
                    ]]
                }]
            }
            
            # 3. Call the public ML endpoint
            headers = {
                'Authorization': f'Bearer {token}', 
                'Content-Type': 'application/json'
            }
            
            response = requests.post(ENDPOINT_URL, json=payload, headers=headers)
            
            if response.status_code == 200:
                result = response.json()
                
                # Extract prediction variables from values array
                prediction_value = result["predictions"][0]["values"][0][0]
                probabilities = result["predictions"][0]["values"][0][1]
                
                # Mapping indexes based on output structure [No, Yes]
                no_prob = probabilities[0] * 100
                yes_prob = probabilities[1] * 100
                
                # 4. Render results interface beautifully
                st.subheader("Analysis Results")
                if prediction_value == "Yes":
                    st.error(f"⚠️ **Action Required:** This patient is flagged as high risk for complications or readmission.")
                    st.metric(label="Risk Probability", value=f"{yes_prob:.2f}%")
                else:
                    st.success(f"✅ **Patient Stable:** Patient metrics match normal progression thresholds.")
                    st.metric(label="Stability Confidence", value=f"{no_prob:.2f}%")
            else:
                st.error(f"API Endpoint Error: Code {response.status_code}")
                st.json(response.json())