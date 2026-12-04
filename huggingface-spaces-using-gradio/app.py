import os

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import spaces


# Hugging Face's free ZeroGPU Spaces want at least one @spaces.GPU function.
# This one does nothing; it only satisfies the platform check.
@spaces.GPU
def _warm_zerogpu():
    return None


_warm_zerogpu()

# Load the four saved artifacts ONCE, at startup (never retrain here).
# All files sit in the root of the Space, next to this app.py.
HERE = os.path.dirname(os.path.abspath(__file__))


def model_path(name):
    return os.path.join(HERE, name)


regression_pipeline = joblib.load(model_path("ridge_regressor_for_monthly_rent.joblib"))
classification_pipeline = joblib.load(
    model_path("gradientboosting_classifier_for_employee_attrition.joblib"))
clustering_artifact = joblib.load(model_path("kmeans_store_segmentation.joblib"))
clustering_scaler = clustering_artifact["scaler"]
clustering_kmeans = clustering_artifact["kmeans"]
arm_artifact = joblib.load(model_path("apriori_recommendation_rules.joblib"))
recommendation_lookup = arm_artifact["recommendation_lookup"]
track_lookup = arm_artifact["track_lookup"]


def blank_to_nan(value):
    """An empty Gradio Number box gives None; the pipelines expect NaN."""
    return float("nan") if value is None else float(value)


# 1. Regression -- monthly rent (KES)
def predict_rent(property_age_years, num_bedrooms, distance_to_cbd_km,
                 garage_size_sqm, amenities_score, nearby_schools_count,
                 property_type, neighborhood, furnishing_status):
    row = pd.DataFrame([{
        "property_age_years": property_age_years,
        "num_bedrooms": num_bedrooms,
        "distance_to_cbd_km": distance_to_cbd_km,
        "garage_size_sqm": blank_to_nan(garage_size_sqm),
        "amenities_score": amenities_score,
        "nearby_schools_count": nearby_schools_count,
        "property_type": property_type,
        "neighborhood": neighborhood,
        "furnishing_status": furnishing_status,
    }])
    # The model was trained on log1p(rent), so undo it with expm1.
    rent = float(np.expm1(regression_pipeline.predict(row)[0]))
    return f"KES {rent:,.2f} per month"


# 2. Classification -- employee attrition (Yes/No)
def predict_attrition(department, job_role_level, education_level,
                      performance_rating, years_at_company,
                      years_since_last_promotion, monthly_salary_kes,
                      overtime_hours_per_month, job_satisfaction_score,
                      work_life_balance_score, distance_from_home_km,
                      num_companies_worked_previously,
                      remote_work_days_per_week, bonus_amount_kes):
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
        "bonus_amount_kes": blank_to_nan(bonus_amount_kes),
    }])
    predicted = classification_pipeline.predict(row)[0]
    probabilities = classification_pipeline.predict_proba(row)[0]
    labels = classification_pipeline.named_steps["model"].classes_
    lines = "\n".join(f"  {label}: {p:.1%}" for label, p in zip(labels, probabilities))
    return f"Predicted attrition: {predicted}\n\n{lines}"


# 3. Clustering -- store segment
def predict_segment(monthly_revenue_kes, daily_foot_traffic, staff_count,
                    store_size_sqm, avg_basket_size_kes):
    row = pd.DataFrame([{
        "monthly_revenue_kes": monthly_revenue_kes,
        "daily_foot_traffic": daily_foot_traffic,
        "staff_count": staff_count,
        "store_size_sqm": store_size_sqm,
        "avg_basket_size_kes": avg_basket_size_kes,
    }])
    scaled = clustering_scaler.transform(row[list(clustering_scaler.feature_names_in_)])
    return f"Assigned segment: Cluster {int(clustering_kmeans.predict(scaled)[0])}"


# 4. Association rules -- recommend tracks
def recommend_tracks(cart_text, top_n):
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
        return "No recommendations for this cart. Try track IDs such as M10, M09."
    return "\n".join(
        f"{track_lookup.loc[t, 'item_name']} ({t}, {track_lookup.loc[t, 'category']})"
        f"  --  confidence {c:.1%}, lift {lift:.2f}"
        for t, (c, lift) in ranked)


with gr.Blocks(title="Model Validation Demos") as demo:
    gr.Markdown("# Model Validation Demos\nSwitch tabs to try a different model.")

    with gr.Tab("Monthly Rent Regressor"):
        gr.Interface(
            fn=predict_rent,
            inputs=[
                gr.Number(label="Property age (years)", value=5),
                gr.Number(label="Number of bedrooms", value=3),
                gr.Number(label="Distance to CBD (km)", value=8),
                gr.Number(label="Garage size (sqm) - leave empty if none", value=None),
                gr.Number(label="Amenities score", value=70),
                gr.Number(label="Nearby schools", value=3),
                gr.Dropdown(
                    label="Property type",
                    choices=["Apartment", "Bungalow", "Maisonette", "Studio", "Townhouse"],
                    value="Apartment"),
                gr.Dropdown(
                    label="Neighborhood",
                    choices=["Karen", "Kilimani", "Ngong Road", "Ruaka", "South B",
                             "Westlands"],
                    value="Kilimani"),
                gr.Dropdown(
                    label="Furnishing status",
                    choices=["Unfurnished", "Semi-Furnished", "Fully Furnished"],
                    value="Unfurnished"),
            ],
            outputs=gr.Textbox(label="Predicted monthly rent"),
        )

    with gr.Tab("Employee Attrition Classifier"):
        gr.Interface(
            fn=predict_attrition,
            inputs=[
                gr.Dropdown(label="Department",
                            choices=["Engineering", "Finance", "HR", "Operations", "Sales"],
                            value="Sales"),
                gr.Dropdown(label="Job role level",
                            choices=["Junior", "Mid", "Senior", "Lead"], value="Mid"),
                gr.Dropdown(label="Education level",
                            choices=["Diploma", "Bachelor's", "Master's", "PhD"],
                            value="Bachelor's"),
                gr.Dropdown(label="Performance rating",
                            choices=["Low", "Average", "High", "Outstanding"],
                            value="Average"),
                gr.Number(label="Years at company", value=3),
                gr.Number(label="Years since last promotion", value=2),
                gr.Number(label="Monthly salary (KES)", value=85000),
                gr.Number(label="Overtime hours per month", value=20),
                gr.Number(label="Job satisfaction score", value=3),
                gr.Number(label="Work-life balance score", value=2),
                gr.Number(label="Distance from home (km)", value=12),
                gr.Number(label="Companies worked at before", value=2),
                gr.Number(label="Remote work days per week", value=1),
                gr.Number(label="Bonus amount (KES) - leave empty if none", value=None),
            ],
            outputs=gr.Textbox(label="Prediction"),
        )

    with gr.Tab("Store Segmenter"):
        gr.Interface(
            fn=predict_segment,
            inputs=[
                gr.Number(label="Monthly revenue (KES)", value=1200000),
                gr.Number(label="Daily foot traffic", value=450),
                gr.Number(label="Staff count", value=12),
                gr.Number(label="Store size (sqm)", value=180),
                gr.Number(label="Average basket size (KES)", value=1500),
            ],
            outputs=gr.Textbox(label="Prediction"),
        )

    with gr.Tab("Track Recommender"):
        gr.Interface(
            fn=recommend_tracks,
            inputs=[
                gr.Textbox(label="Cart (comma-separated track IDs)", value="M10, M09"),
                gr.Number(label="Top N recommendations", value=3),
            ],
            outputs=gr.Textbox(label="Recommendations"),
        )

if __name__ == "__main__":
    demo.launch()
