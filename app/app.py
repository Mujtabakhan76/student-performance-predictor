import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ----------------------------------------------------------------------
# Page config
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ----------------------------------------------------------------------
# Load model artifacts
# ----------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(BASE_DIR, "model", "rf_model.pkl"))
    le = joblib.load(os.path.join(BASE_DIR, "model", "label_encoder.pkl"))
    features = joblib.load(os.path.join(BASE_DIR, "model", "features.pkl"))
    return model, le, features

model, le, FEATURES = load_artifacts()

# ----------------------------------------------------------------------
# Custom CSS — Dark Navy + Gold Luxury Theme
# ----------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700;800&family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --navy-900: #0a0e1a;
        --navy-800: #0f1524;
        --navy-700: #161d31;
        --navy-600: #1e2740;
        --gold: #c9a24b;
        --gold-light: #e0c078;
        --text-light: #e8e6df;
        --text-muted: #8b92a8;
    }

    .stApp {
        background: linear-gradient(180deg, #0a0e1a 0%, #0f1524 100%);
        color: var(--text-light);
    }

    /* Center the main content instead of hugging the left edge */
    .block-container,
    [data-testid="stMainBlockContainer"],
    [data-testid="block-container"] {
        max-width: 900px !important;
        margin-left: auto !important;
        margin-right: auto !important;
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }

    /* Number input boxes next to sliders */
    .stNumberInput input {
        background: rgba(201, 162, 75, 0.08) !important;
        border: 1px solid rgba(201, 162, 75, 0.35) !important;
        color: var(--gold-light) !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
    }
    .stNumberInput button {
        background: rgba(201, 162, 75, 0.12) !important;
        border-color: rgba(201, 162, 75, 0.35) !important;
    }

    /* Slider label text visibility */
    .stSlider label, .stNumberInput label {
        color: var(--text-light) !important;
        font-size: 0.88rem !important;
    }

    /* Slider current value text */
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"] {
        color: var(--text-muted) !important;
    }

    /* Section container card */
    .input-section {
        background: linear-gradient(145deg, #10162800, #10162800);
        margin-bottom: 8px;
    }

    /* Headings */
    h1, h2, h3 {
        font-family: 'Playfair Display', serif !important;
        color: var(--text-light) !important;
        letter-spacing: 0.3px;
    }

    .hero-title {
        font-family: 'Playfair Display', serif;
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(120deg, #e0c078, #c9a24b 60%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }

    .hero-subtitle {
        font-family: 'Inter', sans-serif;
        color: var(--text-muted);
        font-size: 1.02rem;
        margin-top: 4px;
        letter-spacing: 0.2px;
    }

    .gold-divider {
        height: 1px;
        background: linear-gradient(90deg, rgba(201,162,75,0.9), rgba(201,162,75,0.05));
        margin: 18px 0 28px 0;
        border: none;
    }

    /* Section labels */
    .section-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: var(--gold);
        margin-bottom: 6px;
        margin-top: 10px;
    }

    /* Cards */
    .result-card {
        background: linear-gradient(145deg, #131a2c, #0f1524);
        border: 1px solid rgba(201, 162, 75, 0.25);
        border-radius: 14px;
        padding: 32px;
        text-align: center;
        box-shadow: 0 8px 30px rgba(0,0,0,0.35);
    }

    .category-badge {
        display: inline-block;
        font-family: 'Playfair Display', serif;
        font-size: 2.2rem;
        font-weight: 700;
        padding: 6px 28px;
        border-radius: 8px;
        margin: 10px 0 4px 0;
    }

    .metric-box {
        background: rgba(201, 162, 75, 0.06);
        border: 1px solid rgba(201, 162, 75, 0.18);
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 10px;
    }

    .reason-item {
        font-family: 'Inter', sans-serif;
        font-size: 0.94rem;
        color: var(--text-light);
        padding: 8px 0;
        border-bottom: 1px solid rgba(201,162,75,0.08);
    }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(120deg, #c9a24b, #a9832f);
        color: #0a0e1a;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        border: none;
        border-radius: 8px;
        padding: 12px 0;
        font-size: 1rem;
        letter-spacing: 0.5px;
        transition: all 0.2s ease;
        width: 100%;
    }
    .stButton>button:hover {
        background: linear-gradient(120deg, #e0c078, #c9a24b);
        transform: translateY(-1px);
        box-shadow: 0 4px 18px rgba(201,162,75,0.35);
    }

    /* Sliders */
    .stSlider [data-baseweb="slider"] {
        margin-top: 6px;
    }

    /* Footer */
    .footer-note {
        text-align: center;
        color: var(--text-muted);
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid rgba(201,162,75,0.1);
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Category styling
# ----------------------------------------------------------------------
CATEGORY_STYLE = {
    "Excellent": {"color": "#4ade80", "bg": "rgba(74, 222, 128, 0.1)", "msg": "Outstanding academic discipline and consistency."},
    "Good":      {"color": "#c9a24b", "bg": "rgba(201, 162, 75, 0.1)", "msg": "Solid performance with room to reach excellence."},
    "Average":   {"color": "#f0a830", "bg": "rgba(240, 168, 48, 0.1)", "msg": "Meeting the basics — targeted improvement recommended."},
    "Poor":      {"color": "#f04848", "bg": "rgba(240, 72, 72, 0.1)", "msg": "At risk — early intervention strongly recommended."},
}

# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.markdown('<div class="hero-title">Student Performance Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">AI-driven academic insight based on discipline, habits & lifestyle — not just marks.</div>', unsafe_allow_html=True)
st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Helper: slider + editable number box, kept in sync (both directions)
# ----------------------------------------------------------------------
def linked_input(label, min_v, max_v, default, step, key):
    slider_key = f"{key}_slider"
    number_key = f"{key}_number"

    # Seed both widgets with the same starting value, only once
    if slider_key not in st.session_state:
        st.session_state[slider_key] = default
    if number_key not in st.session_state:
        st.session_state[number_key] = default

    def on_slider_change():
        st.session_state[number_key] = st.session_state[slider_key]

    def on_number_change():
        st.session_state[slider_key] = st.session_state[number_key]

    col_a, col_b = st.columns([3, 1.2])
    with col_a:
        st.slider(
            label, min_v, max_v,
            step=step, key=slider_key, on_change=on_slider_change
        )
    with col_b:
        st.number_input(
            "‎", min_v, max_v,
            step=step, key=number_key, on_change=on_number_change,
            label_visibility="collapsed"
        )
    return st.session_state[slider_key]


# ----------------------------------------------------------------------
# Student Profile Inputs — centered on main page, 2-column grid
# ----------------------------------------------------------------------
st.markdown("### 📋 Student Profile")
st.caption("Adjust the inputs below to reflect the student's habits.")

st.markdown('<div class="section-label">Attendance & Discipline</div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
with c1:
    attendance_percentage = linked_input("Attendance Percentage (%)", 30, 100, 85, 1, "attendance")
    leaves_taken = linked_input("Leaves Taken (per month)", 0, 15, 2, 1, "leaves")
with c2:
    late_arrivals = linked_input("Late Arrivals (per month)", 0, 20, 3, 1, "late")
    class_participation = linked_input("Class Participation (0-10)", 0.0, 10.0, 6.5, 0.5, "participation")

st.markdown('<div class="section-label">Study Habits</div>', unsafe_allow_html=True)
c3, c4 = st.columns(2)
with c3:
    study_hours_per_day = linked_input("Study Hours per Day", 0.0, 10.0, 3.0, 0.5, "study_hours")
    homework_completion_rate = linked_input("Homework Completion Rate (%)", 0, 100, 75, 1, "homework")
    revision_frequency = linked_input("Revision Frequency (times/week)", 0, 7, 3, 1, "revision")
    group_study_hours = linked_input("Group Study (hours/week)", 0.0, 8.0, 2.0, 0.5, "group_study")
with c4:
    self_study_hours = linked_input("Self-Study Hours (daily)", 0.0, 6.0, 1.5, 0.5, "self_study")
    assignment_on_time_rate = linked_input("Assignments Submitted On Time (%)", 0, 100, 70, 1, "assignment")
    library_visits_per_week = linked_input("Library Visits per Week", 0, 7, 2, 1, "library")

st.markdown('<div class="section-label">Lifestyle & Behavior</div>', unsafe_allow_html=True)
c5, c6 = st.columns(2)
with c5:
    sleep_hours = linked_input("Sleep Hours (daily)", 3.0, 10.0, 7.0, 0.5, "sleep")
    social_media_hours = linked_input("Social Media Usage (hours/day)", 0.0, 8.0, 2.0, 0.5, "social")
    stress_level = linked_input("Stress Level (0-10)", 1.0, 10.0, 5.0, 0.5, "stress")
    extracurricular_hours = linked_input("Extracurricular Activities (hours/week)", 0.0, 8.0, 2.0, 0.5, "extracurricular")
with c6:
    mobile_usage_hours = linked_input("Mobile Usage (hours/day)", 0.0, 10.0, 3.0, 0.5, "mobile")
    internet_study_hours = linked_input("Internet Usage for Study (hours/day)", 0.0, 6.0, 1.5, 0.5, "internet")
    motivation_level = linked_input("Motivation Level (0-10)", 1.0, 10.0, 6.0, 0.5, "motivation")

st.markdown("<br>", unsafe_allow_html=True)
predict_btn = st.button("🔮 Predict Performance")
st.markdown('<hr class="gold-divider">', unsafe_allow_html=True)

# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
if predict_btn:
    input_data = pd.DataFrame([{
        "attendance_percentage": attendance_percentage,
        "late_arrivals": late_arrivals,
        "leaves_taken": leaves_taken,
        "class_participation": class_participation,
        "study_hours_per_day": study_hours_per_day,
        "self_study_hours": self_study_hours,
        "homework_completion_rate": homework_completion_rate,
        "assignment_on_time_rate": assignment_on_time_rate,
        "revision_frequency": revision_frequency,
        "library_visits_per_week": library_visits_per_week,
        "group_study_hours": group_study_hours,
        "sleep_hours": sleep_hours,
        "mobile_usage_hours": mobile_usage_hours,
        "social_media_hours": social_media_hours,
        "internet_study_hours": internet_study_hours,
        "stress_level": stress_level,
        "motivation_level": motivation_level,
        "extracurricular_hours": extracurricular_hours,
    }])[FEATURES]

    pred_encoded = model.predict(input_data)[0]
    pred_label = le.inverse_transform([pred_encoded])[0]
    probs = model.predict_proba(input_data)[0]
    confidence = probs[pred_encoded] * 100

    style = CATEGORY_STYLE[pred_label]

    col1, col2 = st.columns([1.1, 1])

    with col1:
        st.markdown(f"""
        <div class="result-card">
            <div class="section-label">Predicted Category</div>
            <div class="category-badge" style="color:{style['color']}; background:{style['bg']};">{pred_label}</div>
            <div style="color:var(--text-muted); font-family:'Inter',sans-serif; margin-top:8px;">{style['msg']}</div>
            <div style="margin-top:18px; font-family:'Inter',sans-serif; color:var(--text-muted); font-size:0.9rem;">
                Model Confidence: <span style="color:{style['color']}; font-weight:700;">{confidence:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-label">Category Probabilities</div>', unsafe_allow_html=True)
        prob_df = pd.DataFrame({
            "Category": le.classes_,
            "Probability": probs * 100
        }).sort_values("Probability", ascending=True)
        st.bar_chart(prob_df.set_index("Category"), horizontal=True, color="#c9a24b")

    with col2:
        st.markdown('<div class="section-label">Key Influencing Factors</div>', unsafe_allow_html=True)

        importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False).head(6)
        pretty_names = {
            "assignment_on_time_rate": "Assignment Submission Timeliness",
            "homework_completion_rate": "Homework Completion Rate",
            "attendance_percentage": "Attendance Percentage",
            "study_hours_per_day": "Daily Study Hours",
            "self_study_hours": "Self-Study Hours",
            "revision_frequency": "Revision Frequency",
            "motivation_level": "Motivation Level",
            "class_participation": "Class Participation",
            "library_visits_per_week": "Library Visits",
            "late_arrivals": "Late Arrivals",
        }
        for feat, imp in importances.items():
            name = pretty_names.get(feat, feat.replace("_", " ").title())
            st.markdown(f"""
            <div class="metric-box">
                <div class="reason-item" style="border:none; display:flex; justify-content:space-between;">
                    <span>{name}</span>
                    <span style="color:var(--gold); font-weight:700;">{imp*100:.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="section-label" style="margin-top:20px;">Personalized Notes</div>', unsafe_allow_html=True)
        notes = []
        if attendance_percentage < 75:
            notes.append("Attendance is below a healthy threshold — this is one of the strongest predictors of performance.")
        if homework_completion_rate < 70:
            notes.append("Homework completion rate is low — improving this consistently boosts predicted category.")
        if mobile_usage_hours > 4:
            notes.append("Mobile usage is relatively high — reducing distraction time may free up study capacity.")
        if sleep_hours < 6:
            notes.append("Sleep hours are below recommended levels, which can affect focus and retention.")
        if study_hours_per_day < 2:
            notes.append("Daily study hours are on the lower side compared to top-performing peers.")
        if motivation_level < 5:
            notes.append("Motivation level appears low — this strongly correlates with consistency over time.")
        if not notes:
            notes.append("This profile reflects balanced, healthy academic habits across all major areas.")

        for n in notes:
            st.markdown(f'<div class="reason-item">• {n}</div>', unsafe_allow_html=True)

else:
    st.markdown("""
    <div class="result-card">
        <div style="font-family:'Playfair Display', serif; font-size:1.3rem; color:var(--text-light);">
            Configure the student profile in the sidebar
        </div>
        <div style="color:var(--text-muted); font-family:'Inter',sans-serif; margin-top:8px;">
            Then click <b style="color:var(--gold);">Predict Performance</b> to generate the assessment.
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="footer-note">Student Performance Predictor · Built with Random Forest · Behavioral & Lifestyle Analysis Model</div>', unsafe_allow_html=True)
