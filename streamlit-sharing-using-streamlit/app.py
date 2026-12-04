import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = "./model"  # relative to the REPOSITORY ROOT on Streamlit Cloud

st.set_page_config(page_title="Model Validation Demos", layout="centered")


# Load the four saved artifacts ONCE. Streamlit re-runs this script on every
# click, so @st.cache_resource stops the files being re-read each time.
@st.cache_resource
def load_artifacts():
    regression = joblib.load(os.path.join(MODEL_DIR, "ridge_regressor_for_monthly_rent.joblib"))
    classification = joblib.load(os.path.join(
        MODEL_DIR, "gradientboosting_classifier_for_employee_attrition.joblib"))
    clustering = joblib.load(os.path.join(MODEL_DIR, "kmeans_store_segmentation.joblib"))
    arm = joblib.load(os.path.join(MODEL_DIR, "apriori_recommendation_rules.joblib"))
    return regression, classification, clustering, arm


regression_pipeline, classification_pipeline, clustering_artifact, arm_artifact = load_artifacts()
clustering_scaler = clustering_artifact["scaler"]
clustering_kmeans = clustering_artifact["kmeans"]
recommendation_lookup = arm_artifact["recommendation_lookup"]
track_lookup = arm_artifact["track_lookup"]


def text_to_float_or_nan(text):
    """Empty box -> NaN, so the pipeline's imputer handles it."""
    text = text.strip()
    return float(text) if text else float("nan")


st.title("Model Validation Demos")

tab_rent, tab_attrition, tab_segment, tab_tracks = st.tabs([
    "Monthly Rent Regressor", "Employee Attrition Classifier",
    "Store Segmenter", "Track Recommender",
])

# 1. Regression
with tab_rent:
    with st.form("rent_form"):
        property_age_years = st.number_input("Property age (years)", min_value=0.0, value=5.0)
        num_bedrooms = st.number_input("Number of bedrooms", min_value=0, value=3)
        distance_to_cbd_km = st.number_input("Distance to CBD (km)", min_value=0.0, value=8.0)
        garage_text = st.text_input("Garage size (sqm) - leave empty if none", "")
        amenities_score = st.number_input("Amenities score", min_value=0.0, value=70.0)
        nearby_schools_count = st.number_input("Nearby schools", min_value=0, value=3)
        property_type = st.selectbox(
            "Property type", ["Apartment", "Bungalow", "Maisonette", "Studio", "Townhouse"])
        neighborhood = st.selectbox(
            "Neighborhood",
            ["Karen", "Kilimani", "Ngong Road", "Ruaka", "South B", "Westlands"],
            index=1)
        furnishing_status = st.selectbox(
            "Furnishing status", ["Unfurnished", "Semi-Furnished", "Fully Furnished"])
        submitted_rent = st.form_submit_button("Predict rent")

    if submitted_rent:
        try:
            row = pd.DataFrame([{
                "property_age_years": property_age_years,
                "num_bedrooms": num_bedrooms,
                "distance_to_cbd_km": distance_to_cbd_km,
                "garage_size_sqm": text_to_float_or_nan(garage_text),
                "amenities_score": amenities_score,
                "nearby_schools_count": nearby_schools_count,
                "property_type": property_type,
                "neighborhood": neighborhood,
                "furnishing_status": furnishing_status,
            }])
            # The model was trained on log1p(rent), so undo it with expm1.
            rent = float(np.expm1(regression_pipeline.predict(row)[0]))
            st.success(f"Predicted monthly rent: KES {rent:,.2f}")
        except ValueError:
            st.error("Garage size must be a number, or left empty.")

# 2. Classification
with tab_attrition:
    with st.form("attrition_form"):
        department = st.selectbox(
            "Department", ["Engineering", "Finance", "HR", "Operations", "Sales"], index=4)
        job_role_level = st.selectbox(
            "Job role level", ["Junior", "Mid", "Senior", "Lead"], index=1)
        education_level = st.selectbox(
            "Education level", ["Diploma", "Bachelor's", "Master's", "PhD"], index=1)
        performance_rating = st.selectbox(
            "Performance rating", ["Low", "Average", "High", "Outstanding"], index=1)
        years_at_company = st.number_input("Years at company", min_value=0.0, value=3.0)
        years_since_last_promotion = st.number_input(
            "Years since last promotion", min_value=0.0, value=2.0)
        monthly_salary_kes = st.number_input(
            "Monthly salary (KES)", min_value=0.0, value=85000.0)
        overtime_hours_per_month = st.number_input(
            "Overtime hours per month", min_value=0.0, value=20.0)
        job_satisfaction_score = st.number_input(
            "Job satisfaction score", min_value=0.0, value=3.0)
        work_life_balance_score = st.number_input(
            "Work-life balance score", min_value=0.0, value=2.0)
        distance_from_home_km = st.number_input(
            "Distance from home (km)", min_value=0.0, value=12.0)
        num_companies_worked_previously = st.number_input(
            "Companies worked at before", min_value=0, value=2)
        remote_work_days_per_week = st.number_input(
            "Remote work days per week", min_value=0, max_value=5, value=1)
        bonus_text = st.text_input("Bonus amount (KES) - leave empty if none", "")
        submitted_attrition = st.form_submit_button("Predict attrition")

    if submitted_attrition:
        try:
            row = pd.DataFrame([{
                "department": department,
                "job_role_level": job_role_level,
                "education_level": education_level,
                "performance_rating": performance_rating,
                "years_at_company": years_at_company,
                "years_since_last_promotion": years_since_last_promotion,
                "monthly_salary_kes": monthly_salary_kes,
                "overtime_hours_per_month": overtime_hours_per_month,
                "job_satisfaction_score": job_satisfaction_score,
                "work_life_balance_score": work_life_balance_score,
                "distance_from_home_km": distance_from_home_km,
                "num_companies_worked_previously": num_companies_worked_previously,
                "remote_work_days_per_week": remote_work_days_per_week,
                "bonus_amount_kes": text_to_float_or_nan(bonus_text),
            }])
            predicted = classification_pipeline.predict(row)[0]
            probabilities = classification_pipeline.predict_proba(row)[0]
            labels = classification_pipeline.named_steps["model"].classes_
            st.success(f"Predicted attrition: {predicted}")
            for label, p in zip(labels, probabilities):
                st.write(f"{label}: {p:.1%}")
        except ValueError:
            st.error("Bonus amount must be a number, or left empty.")

# 3. Clustering
with tab_segment:
    with st.form("segment_form"):
        monthly_revenue_kes = st.number_input(
            "Monthly revenue (KES)", min_value=0.0, value=1200000.0)
        daily_foot_traffic = st.number_input("Daily foot traffic", min_value=0.0, value=450.0)
        staff_count = st.number_input("Staff count", min_value=0, value=12)
        store_size_sqm = st.number_input("Store size (sqm)", min_value=0.0, value=180.0)
        avg_basket_size_kes = st.number_input(
            "Average basket size (KES)", min_value=0.0, value=1500.0)
        submitted_segment = st.form_submit_button("Predict segment")

    if submitted_segment:
        row = pd.DataFrame([{
            "monthly_revenue_kes": monthly_revenue_kes,
            "daily_foot_traffic": daily_foot_traffic,
            "staff_count": staff_count,
            "store_size_sqm": store_size_sqm,
            "avg_basket_size_kes": avg_basket_size_kes,
        }])
        scaled = clustering_scaler.transform(row[list(clustering_scaler.feature_names_in_)])
        st.success(f"Assigned segment: Cluster {int(clustering_kmeans.predict(scaled)[0])}")

# 4. Association rules
with tab_tracks:
    with st.form("tracks_form"):
        cart_text = st.text_input("Cart (comma-separated track IDs)", "M10, M09")
        top_n = st.number_input("Top N recommendations", min_value=1, value=3)
        submitted_tracks = st.form_submit_button("Get recommendations")

    if submitted_tracks:
        cart = {t.strip() for t in cart_text.split(",") if t.strip()}
        candidates = {}
        for antecedent, consequents in recommendation_lookup.items():
            if antecedent.issubset(cart):
                for track_id, confidence, lift in consequents:
                    if track_id not in cart:
                        if track_id not in candidates or confidence > candidates[track_id][0]:
                            candidates[track_id] = (confidence, lift)
        ranked = sorted(candidates.items(), key=lambda kv: kv[1][0], reverse=True)[:int(top_n)]
        if not ranked:
            st.warning("No recommendations for this cart. Try track IDs such as M10, M09.")
        else:
            for track_id, (confidence, lift) in ranked:
                st.write(
                    f"**{track_lookup.loc[track_id, 'item_name']}** ({track_id}, "
                    f"{track_lookup.loc[track_id, 'category']}) - "
                    f"confidence {confidence:.1%}, lift {lift:.2f}")
