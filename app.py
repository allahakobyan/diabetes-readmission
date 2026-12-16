# Website of the project
# Run it with run_app.bat (double-click), or in the terminal:
#   .venv\Scripts\python.exe -m streamlit run app.py

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Diabetes readmission", layout="wide")

# Small animation: each block slides up and appears when we scroll to it
st.markdown("""
<style>
.element-container {
    animation: appear linear both;
    animation-timeline: view();
    animation-range: entry 0% cover 25%;
}
@keyframes appear {
    from { opacity: 0; transform: translateY(40px); }
    to { opacity: 1; transform: translateY(0); }
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------
# Load the data, the results and the model
# ---------------------------------------------
df = pd.read_csv("data/processed/diabetes_clean.csv")
comparison = pd.read_csv("models/model_comparison.csv", index_col="model")
saved = joblib.load("models/best_model.joblib")   # made in notebook 06
model = saved["model"]
scaler = saved["scaler"]
columns = saved["columns"]

features = [c for c in df.columns if c not in ["encounter_id", "patient_nbr", "readmitted", "readmitted_30"]]


# ---------------------------------------------
# 1. Title
# ---------------------------------------------
st.title("Will this diabetic patient come back to hospital within 30 days?")
st.write("Final Machine Learning project - UFAR, Universite de Toulouse. Scroll down to see the project.")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Hospital stays", "99,340")
col2.metric("US hospitals", "130")
col3.metric("Readmitted within 30 days", "11.4%")
col4.metric("Best model ROC-AUC", round(comparison["Test ROC-AUC"].max(), 3))


# ---------------------------------------------
# 2. Problem
# ---------------------------------------------
st.header("1. The problem")
st.write("""
About 1 diabetic patient in 9 comes back to hospital within 30 days.
A hospital cannot call every patient after discharge, so the goal is to find the patients with the highest risk.
This is a binary classification problem: readmitted within 30 days (1) or not (0).
""")
st.image("figures/02_target_distribution.png", width=600)


# ---------------------------------------------
# 3. Data
# ---------------------------------------------
st.header("2. The data")
st.write("""
- **UCI dataset:** 101,766 hospital stays of diabetic patients (1999-2008), downloaded with the UCI API.
- **IDs_mapping.csv:** the meaning of the coded columns (admission type, discharge, source).
- **Web scraping (Selenium):** the drug class of each diabetes drug, from the RxClass website.
""")
st.write("Missing values before cleaning:")
st.image("figures/02_missing_values.png", width=600)
st.write("After cleaning: 99,340 stays, 34 features, no missing values.")


# ---------------------------------------------
# 4. EDA
# ---------------------------------------------
st.header("3. What the data shows")
st.subheader("Previous hospital stays = higher risk")

# readmission rate for each number of previous stays (8 = 8 or more)
prior = df["number_inpatient"].clip(upper=8)
rate = df.groupby(prior)["readmitted_30"].mean() * 100
st.bar_chart(rate, x_label="Hospital stays in the previous year (8 = 8 or more)", y_label="Readmitted (%)")
st.write("With 0 previous stays, 8.6% are readmitted. With 8 or more, 49.3%.")

st.subheader("Where the patient goes after the hospital")
rate2 = df.groupby("discharge_disposition")["readmitted_30"].mean().sort_values() * 100
st.bar_chart(rate2, x_label="Readmitted (%)", horizontal=True)

col1, col2 = st.columns(2)
col1.image("figures/05_heatmap_discharge_x_inpatient.png")
col2.image("figures/05_correlation_heatmap.png")
st.write("Every feature is a weak signal (correlation 0.14 at most), so the model must combine many features.")


# ---------------------------------------------
# 5. Models
# ---------------------------------------------
st.header("4. Models")
st.write("""
I trained 4 models from the course: **Logistic Regression, KNN, Decision Tree and Random Forest**.
- Train / test split **by patient**, so the same patient is never in both.
- Tuning with 3-fold cross-validation, only on the training data.
- Class weights, because only 11% of the stays are readmissions.
""")
st.dataframe(comparison.round(3))
st.bar_chart(comparison["Test ROC-AUC"], y_label="Test ROC-AUC")

col1, col2 = st.columns(2)
col1.image("figures/06_roc_curves.png")
col2.image("figures/06_feature_importance.png")
st.image("figures/06_confusion_matrices.png")


# ---------------------------------------------
# 6. Results
# ---------------------------------------------
st.header("5. Best model: Random Forest")
best = comparison.loc["Random Forest"]
col1, col2, col3 = st.columns(3)
col1.metric("ROC-AUC (test)", round(best["Test ROC-AUC"], 3))
col2.metric("Readmissions found (recall)", str(round(best["Recall"] * 100)) + "%")
col3.metric("Top 10% risk group", "2.5x more readmitted")
st.image("figures/06_risk_groups.png", width=700)


# ---------------------------------------------
# 7. Prediction
# ---------------------------------------------
st.header("6. Try it: predict the risk of a patient")
st.write("Choose the information of the patient and click **Predict**.")

# Start from a typical patient: median for numbers, most frequent value for text
number_cols = df[features].select_dtypes(include="number").columns
patient = {}
for col in features:
    if col in number_cols:
        patient[col] = df[col].median()
    else:
        patient[col] = df[col].mode()[0]

col1, col2, col3 = st.columns(3)

age = col1.slider("Age", 5, 95, 65, step=10)
gender = col1.selectbox("Gender", ["Female", "Male"])
time_in_hospital = col1.slider("Days in hospital", 1, 14, 4)
number_diagnoses = col1.slider("Number of diagnoses", 1, 16, 8)

number_inpatient = col2.number_input("Hospital stays in the previous year", 0, 21, 0)
number_emergency = col2.number_input("Emergency visits in the previous year", 0, 76, 0)
number_outpatient = col2.number_input("Outpatient visits in the previous year", 0, 42, 0)
num_medications = col2.slider("Number of medications", 1, 81, 15)

discharge = col3.selectbox("After the hospital", ["Home", "Home with care", "Transferred to facility",
                                                  "Left against advice", "Unknown"])
diagnosis = col3.selectbox("Main diagnosis", ["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
                                              "Musculoskeletal", "Genitourinary", "Neoplasms", "Other"])
a1c = col3.selectbox("HbA1c test", ["Not measured", "Norm", ">7", ">8"])
insulin = col3.selectbox("Insulin", ["No", "Steady", "Up", "Down"])

if st.button("Predict", type="primary"):
    # put the choices into the typical patient
    patient["age"] = age
    patient["gender"] = gender
    patient["time_in_hospital"] = time_in_hospital
    patient["number_diagnoses"] = number_diagnoses
    patient["number_inpatient"] = number_inpatient
    patient["number_emergency"] = number_emergency
    patient["number_outpatient"] = number_outpatient
    patient["total_prior_visits"] = number_inpatient + number_emergency + number_outpatient
    patient["num_medications"] = num_medications
    patient["discharge_disposition"] = discharge
    patient["diag_1_group"] = diagnosis
    patient["A1Cresult"] = a1c
    patient["insulin"] = insulin

    # same preparation as in notebook 06: one-hot encoding, same columns, scaler
    X_new = pd.get_dummies(pd.DataFrame([patient]), dtype=int)
    X_new = X_new.reindex(columns=columns, fill_value=0)
    X_new = scaler.transform(X_new)

    risk = model.predict_proba(X_new)[0, 1]

    if risk >= 0.5:
        st.error(f"High risk: {risk:.0%}. Plan a follow-up call or an early appointment.")
    else:
        st.success(f"Lower risk: {risk:.0%}. Standard discharge.")
    st.write("The score is used to compare patients (it is not an exact probability). Average readmission rate: 11.4%.")


# ---------------------------------------------
# 8. Conclusion
# ---------------------------------------------
st.header("7. Conclusion")
st.write("""
- The strongest factors are previous hospital stays and where the patient goes after discharge.
- Random Forest is the best model (ROC-AUC 0.674), close to published studies on this dataset.
- Readmission is hard to predict from this data, but the model is useful to rank patients:
  the 10% with the highest risk are readmitted 2.5 times more than average.
""")
st.caption("Educational project, not a medical tool. Data: Strack et al. (2014), UCI. Drug classes: NLM RxClass.")
