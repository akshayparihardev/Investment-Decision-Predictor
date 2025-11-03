import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.pyplot as plt

# -------------------------------
# MODEL PREPARATION (unchanged logic)
# -------------------------------
df = pd.read_csv('investment_dataset.csv')

categorical_cols = ['marital_status', 'education_level', 'risk_tolerance', 'investment_knowledge']
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df.drop('investment_decision', axis=1)
y = df['investment_decision']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = LogisticRegression(random_state=42, max_iter=1000)
model.fit(X_scaled, y)

# -------------------------------
# PAGE CONFIG & GLOBAL CSS
# -------------------------------
st.set_page_config(page_title="Investment Decision Predictor", page_icon="💹", layout="centered")

st.markdown("""
<style>
/* hide default Streamlit header & footer and reduce top padding */
header, footer {visibility: hidden;}
div.block-container {padding-top: 0.5rem; padding-bottom: 0.5rem;}

/* gradient background for the whole page */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, #0f1721 0%, #071019 100%);
}

/* centered card wrapper */
.card {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 14px;
  padding: 22px;
  box-shadow: 0 8px 30px rgba(2,6,23,0.6);
  width: 820px;
  margin: 18px auto;
  border: 1px solid rgba(255,255,255,0.03);
}

/* top navbar */
.topbar {
  width: 820px;
  margin: 18px auto 4px;
  padding: 10px 18px;
  border-radius: 12px;
  background: linear-gradient(90deg, rgba(0,140,120,0.95), rgba(0,120,140,0.95));
  color: #fff;
  font-weight: 700;
  font-size: 20px;
  box-shadow: 0 6px 20px rgba(0,0,0,0.45);
}

/* field labels */
label, .stSlider label {
  color: #d7e6e1 !important;
  font-weight: 600;
}

/* compact inputs look (rounder) */
input, select, textarea {
  border-radius: 8px !important;
}

/* full-width green button */
.stButton>button {
  background: linear-gradient(90deg, #00bfa5, #00a894);
  color: white;
  font-weight: 700;
  border-radius: 10px;
  height: 44px;
  width: 100%;
  border: none;
  box-shadow: 0 6px 18px rgba(2,8,10,0.35);
}

/* button hover */
.stButton>button:hover {
  transform: translateY(-2px);
}

/* results */
.result {
  border-radius: 10px;
  padding: 14px;
  margin-top: 14px;
  font-weight: 700;
  text-align: center;
}

/* success / fail */
.success {
  background: linear-gradient(180deg, rgba(46,125,50,0.12), rgba(76,175,80,0.06));
  color: #b9f6ca;
  border: 1px solid rgba(46,125,50,0.18);
}
.failure {
  background: linear-gradient(180deg, rgba(183,28,28,0.12), rgba(244,67,54,0.04));
  color: #ffcdd2;
  border: 1px solid rgba(183,28,28,0.18);
}

/* small footer */
.footer {
  color: #9aa8a3;
  text-align: center;
  font-size: 13px;
  margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# TOP BAR (compact)
# -------------------------------
st.markdown('<div class="topbar">💹 Investment Decision Predictor </div>', unsafe_allow_html=True)

# -------------------------------
# MAIN CARD (two-column compact layout)
# -------------------------------
st.markdown('<div class="card">', unsafe_allow_html=True)

col1, col2 = st.columns([1,1], gap="large")

with col1:
    age = st.number_input("Age", min_value=18, max_value=100, value=30, help="Investor's age")
    annual_income = st.number_input("Annual Income (₹ lakhs)", min_value=1.0, max_value=100.0, value=10.0, help="Annual income in lakhs")
    marital_status = st.selectbox("Marital Status", encoders['marital_status'].classes_, help="Marital status")
    education_level = st.selectbox("Education Level", encoders['education_level'].classes_, help="Highest education")
    has_loan = st.selectbox("Has Loan (0/1)", [0, 1], help="0 = No, 1 = Yes")

with col2:
    communication_freq = st.slider("Communication Frequency (per month)", 0, 30, 5, help="Interactions per month")
    previous_investments = st.slider("Previous Investments", 0, 30, 2, help="Count of previous investments")
    past_investment_return = st.number_input("Past Investment Return (%)", min_value=0.0, max_value=100.0, value=10.0, help="Average historical % return")
    risk_tolerance = st.selectbox("Risk Tolerance", encoders['risk_tolerance'].classes_, help="Risk appetite")
    investment_experience = st.slider("Investment Experience (years)", 0, 40, 5, help="Years of investing")

# compact extra field below
investment_knowledge = st.selectbox("Investment Knowledge", encoders['investment_knowledge'].classes_, help="Beginner / Intermediate / Expert")

# -------------------------------
# PREPARE INPUT (use fitted encoders & scaler)
# -------------------------------
input_df = pd.DataFrame([{
    'age': age,
    'annual_income': annual_income,
    'marital_status': encoders['marital_status'].transform([marital_status])[0],
    'education_level': encoders['education_level'].transform([education_level])[0],
    'has_loan': has_loan,
    'communication_freq': communication_freq,
    'previous_investments': previous_investments,
    'past_investment_return': past_investment_return,
    'risk_tolerance': encoders['risk_tolerance'].transform([risk_tolerance])[0],
    'investment_experience': investment_experience,
    'investment_knowledge': encoders['investment_knowledge'].transform([investment_knowledge])[0]
}])

input_scaled = scaler.transform(input_df)

# -------------------------------
# PREDICTION BUTTON + OUTPUT (probability + bar)
# -------------------------------
col_btn, col_space = st.columns([1, 0.2])
with col_btn:
    if st.button("Predict"):
        prob = float(model.predict_proba(input_scaled)[:,1][0])
        pred = int(prob >= 0.5)

        # result box
        if pred == 1:
            st.markdown(f'<div class="result success">✅ Likely to invest — <span style="color:#e8f5e9;">{prob*100:.1f}%</span></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result failure">🚫 Not likely — <span style="color:#ffdede;">{(1-prob)*100:.1f}%</span></div>', unsafe_allow_html=True)

        # probability bar
        st.progress(int(prob*100))

        # small detail line
        st.write(f"**Predicted probability:** {prob:.3f} — **Decision**: {'Invest' if pred==1 else 'No Invest'}")

# -------------------------------
# Feature importance (collapsible, neat)
# -------------------------------
with st.expander("Feature importance (coefficients)", expanded=False):
    coefs = model.coef_.flatten()
    feature_names = X.columns.tolist()
    fi = pd.DataFrame({'feature': feature_names, 'coef': coefs})
    fi['abs'] = fi['coef'].abs()
    fi = fi.sort_values('abs', ascending=False).drop(columns='abs')
    fig, ax = plt.subplots(figsize=(7,3.8))
    ax.barh(fi['feature'], fi['coef'], color=['#00bfa5' if v>0 else '#ff7043' for v in fi['coef']])
    ax.set_xlabel("Coefficient (positive -> increases investment probability)")
    ax.grid(False)
    plt.gca().invert_yaxis()
    st.pyplot(fig)

st.markdown('</div>', unsafe_allow_html=True)  # end card
