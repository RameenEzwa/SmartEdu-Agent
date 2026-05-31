# =============================================================================
# AI Student Performance Assistant — Streamlit Web Application
# SDG 4: Quality Education | Vision 2030 & 2035 Aligned
# =============================================================================
# Role-based access control with three portals:
#   student  / learn2030  →  AI Predictor + Study Recommendations
#   teacher  / edu4all    →  Analytics Dashboard + At-Risk Tracker
#   admin    / sys2035    →  Dataset Admin + Data Integrity Panel
# =============================================================================

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, accuracy_score

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Student Performance Assistant",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS  — Canva / Dusk high-contrast palette
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global ── */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f0f0f0;
}
[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    border-right: 2px solid #e94560;
}
section[data-testid="stSidebar"] * { color: #f0f0f0 !important; }

/* ── Headings ── */
h1, h2, h3 { color: #ffffff !important; }
h1 { font-size: 2.6rem !important; letter-spacing: -0.5px; }

/* ── Accent banner ── */
.sdg-banner {
    background: linear-gradient(90deg, #e94560 0%, #f5a623 50%, #0f3460 100%);
    border-radius: 14px;
    padding: 22px 28px;
    margin-bottom: 20px;
    color: #fff;
}
.sdg-banner h2 { color: #fff !important; margin: 0 0 8px 0; font-size: 1.5rem; }
.sdg-banner p  { margin: 0; font-size: 0.97rem; line-height: 1.6; opacity: 0.93; }

/* ── Cards ── */
.role-card {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(233,69,96,0.4);
    border-radius: 14px;
    padding: 22px 24px;
    margin-bottom: 16px;
    backdrop-filter: blur(6px);
}
.role-card h3 { color: #f5a623 !important; margin: 0 0 6px 0; font-size: 1.1rem; }
.role-card p  { margin: 0; font-size: 0.88rem; color: #ccc; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(245,166,35,0.35);
    border-radius: 12px;
    padding: 16px 20px !important;
}
[data-testid="stMetricLabel"] { color: #f5a623 !important; font-weight: 600; }
[data-testid="stMetricValue"] { color: #ffffff !important; font-size: 2rem !important; }
[data-testid="stMetricDelta"] { font-size: 0.85rem !important; }

/* ── Login box ── */
.login-box {
    background: rgba(255,255,255,0.06);
    border: 1.5px solid #e94560;
    border-radius: 18px;
    padding: 32px 36px;
    backdrop-filter: blur(10px);
    box-shadow: 0 8px 40px rgba(233,69,96,0.2);
}
.login-box h2 { color: #f5a623 !important; margin-bottom: 18px; }

/* ── Inputs & selects — dark text on light background for readability ── */
[data-testid="stTextInput"] > div > div > input {
    background: #ffffff !important;
    border: 1.5px solid #e94560 !important;
    color: #1E293B !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
}
[data-testid="stTextInput"] > div > div > input::placeholder {
    color: #64748b !important;
    opacity: 1 !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #f5a623 !important;
    box-shadow: 0 0 0 2px rgba(245,166,35,0.25) !important;
}
[data-testid="stSelectbox"] > div > div {
    background: #ffffff !important;
    border: 1.5px solid #e94560 !important;
    color: #1E293B !important;
    border-radius: 8px !important;
}
[data-testid="stSelectbox"] > div > div > div {
    color: #1E293B !important;
}
/* Selectbox dropdown options */
[data-testid="stSelectbox"] span {
    color: #1E293B !important;
}
/* Expander styling */
[data-testid="stExpander"] {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(233,69,96,0.35) !important;
    border-radius: 12px !important;
    margin-bottom: 10px !important;
}
[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    color: #f0f0f0 !important;
}
[data-testid="stExpander"] summary:hover {
    color: #f5a623 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(90deg, #e94560, #f5a623) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 10px 30px !important;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* ── Section divider ── */
.section-header {
    border-left: 4px solid #e94560;
    padding-left: 14px;
    margin: 28px 0 16px 0;
}
.section-header h2 { color: #f5a623 !important; margin: 0; font-size: 1.35rem; }
.section-header p  { color: #aaa; margin: 4px 0 0 0; font-size: 0.88rem; }

/* ── At-risk badge ── */
.risk-badge {
    display: inline-block;
    background: #e94560;
    color: #fff;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 0.82rem;
    font-weight: 700;
    margin-left: 8px;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #555;
    font-size: 0.78rem;
    padding: 30px 0 10px;
}

/* ── Slider label ── */
[data-testid="stSlider"] label { color: #f0f0f0 !important; }

/* ── Scrollable dataframe ── */
[data-testid="stDataFrame"] { border-radius: 10px; border: 1px solid rgba(233,69,96,0.3); }

/* ── Tabs ── */
[data-testid="stTab"] { color: #f5a623 !important; }
button[data-baseweb="tab"] { color: #ccc !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: #f5a623 !important;
    border-bottom: 3px solid #e94560 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
DATASET_FILE = os.path.join(os.path.dirname(__file__), "StudentPerformanceFactors.csv")

# Exact credentials as required
CREDENTIALS = {
    "student": {"password": "learn2030", "label": "Student Workspace",     "emoji": "📚"},
    "teacher": {"password": "edu4all",   "label": "Teacher & School Admin", "emoji": "🏫"},
    "admin":   {"password": "sys2035",   "label": "System IT Specialist",   "emoji": "🛠️"},
}

FEATURE_COLS = [
    "Hours_Studied", "Attendance", "Sleep_Hours",
    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity",
]

# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (cached — runs once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    """
    Loads and cleans StudentPerformanceFactors.csv (Kaggle, 6,607 rows).
    Returns a clean DataFrame ready for analysis and model training.
    """
    df = pd.read_csv(DATASET_FILE)

    # Drop rows with missing target
    df.dropna(subset=["Exam_Score"], inplace=True)

    # Fill numeric gaps with median (pandas 3.x compatible)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill categorical gaps with mode
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    return df


# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING  (cached — trains once per session)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def train_models(dataset_hash: int):
    """
    Trains two scikit-learn models on the student dataset:
      1. RandomForestRegressor   — predicts numeric exam score
      2. RandomForestClassifier  — predicts Low / Medium / High category

    dataset_hash is a cache-busting key; pass hash(len(df)) to allow
    the admin "reload" button to retrain on fresh data.
    """
    df = load_data()

    # Encode categorical columns for ML
    df_enc = df.copy()
    le_store = {}
    for col in df_enc.select_dtypes(include=["object", "string"]).columns:
        le = LabelEncoder()
        df_enc[col] = le.fit_transform(df_enc[col].astype(str))
        le_store[col] = le

    X = df_enc[FEATURE_COLS]
    y_score = df_enc["Exam_Score"]

    # Performance categories: Low (<60) | Medium (60-74) | High (75+)
    y_cat = pd.cut(
        y_score,
        bins=[0, 59, 74, 200],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )
    valid = y_cat.notna()
    X, y_score, y_cat = X[valid], y_score[valid], y_cat[valid]

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_score, test_size=0.2, random_state=42)
    X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(X, y_cat, test_size=0.2, random_state=42)

    # ── Regressor ──────────────────────────────────────────────────────────
    reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    reg.fit(X_tr, y_tr)
    rmse = np.sqrt(mean_squared_error(y_te, reg.predict(X_te)))

    # ── Classifier ─────────────────────────────────────────────────────────
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_tr_c, y_tr_c)
    acc = accuracy_score(y_te_c, clf.predict(X_te_c))

    return reg, clf, rmse, acc


# ─────────────────────────────────────────────────────────────────────────────
# RECOMMENDATION ENGINE
# (LMSYS / LM Arena API integration mapping documented below)
# ─────────────────────────────────────────────────────────────────────────────
def generate_recommendations(hours, attendance, sleep, prev_score, tutoring, activity):
    """
    Generates contextual study recommendations based on student habits.

    ── LM Arena / LMSYS API Integration Map ──────────────────────────────────
    To upgrade this function to live AI-generated recommendations, replace the
    rule-based logic below with a call to the LMSYS Chat API:

    Endpoint : https://api.lmsys.org/v1/chat/completions
    Method   : POST
    Headers  : {"Authorization": "Bearer <LMSYS_API_KEY>",
                "Content-Type":  "application/json"}
    Body     : {
                  "model": "vicuna-13b",      # or gpt-4, claude-3, etc.
                  "messages": [
                      {"role": "system",
                       "content": "You are an expert educational advisor..."},
                      {"role": "user",
                       "content": f"Student profile: study={hours}h, "
                                  f"attendance={attendance}%, sleep={sleep}h, "
                                  f"prev_score={prev_score}. "
                                  "Give 5 personalised study tips."}
                  ],
                  "temperature": 0.7,
                  "max_tokens": 400
               }
    Response: response.json()["choices"][0]["message"]["content"]
    ──────────────────────────────────────────────────────────────────────────

    Current implementation: deterministic rule-based engine (no API key required).
    """
    tips = []

    # Study hours analysis
    if hours < 10:
        tips.append(("🔴 Study Time", f"Only {hours:.0f} hrs/week is very low. Target at least 15–20 hrs."))
    elif hours < 18:
        tips.append(("🟡 Study Time", f"{hours:.0f} hrs/week is below average. Adding 5 more hours could lift your score."))
    else:
        tips.append(("🟢 Study Time", f"{hours:.0f} hrs/week — excellent dedication. Maintain consistency."))

    # Attendance
    if attendance < 70:
        tips.append(("🔴 Attendance", f"{attendance:.0f}% is critically low. Attend at least 80% of classes."))
    elif attendance < 85:
        tips.append(("🟡 Attendance", f"{attendance:.0f}% — try to reach 90%+ for best results."))
    else:
        tips.append(("🟢 Attendance", f"{attendance:.0f}% — great class participation. Keep it up!"))

    # Sleep
    if sleep < 6:
        tips.append(("🔴 Sleep", "Less than 6 hours impairs memory consolidation. Aim for 7–9 hours."))
    elif sleep > 9:
        tips.append(("🟡 Sleep", "Oversleeping can reduce alertness. Optimal range is 7–9 hours."))
    else:
        tips.append(("🟢 Sleep", f"{sleep:.0f} hrs/night — perfect for cognitive performance."))

    # Previous score
    if prev_score < 60:
        tips.append(("🔴 Past Performance", "Score below 60 suggests gaps. Seek tutoring and revise fundamentals."))
    elif prev_score < 75:
        tips.append(("🟡 Past Performance", "Solid foundation. Focus on weaker topics and practice past papers."))
    else:
        tips.append(("🟢 Past Performance", "Strong academic history. Challenge yourself with advanced material."))

    # Tutoring
    if tutoring == 0:
        tips.append(("💡 Tutoring", "No tutoring sessions recorded. Even 1 session/month can significantly help."))
    else:
        tips.append(("💡 Tutoring", f"{tutoring:.0f} session(s)/month — good. Ask targeted questions each session."))

    # Physical activity
    if activity < 1:
        tips.append(("🏃 Physical Activity", "Zero physical activity detected. Exercise boosts memory and focus."))
    else:
        tips.append(("🏃 Physical Activity", f"{activity:.0f} hr(s)/week of exercise — great for mental stamina."))

    # General strategies
    tips.append(("📖 Study Method", "Use active recall and spaced repetition — proven to outperform re-reading."))
    tips.append(("⏱️ Technique", "Try the Pomodoro method: 25 min focused work, 5 min break, repeat 4×, then rest 15 min."))

    return tips


# ─────────────────────────────────────────────────────────────────────────────
# VIEWS
# ─────────────────────────────────────────────────────────────────────────────

def show_student_view(df, reg_model, clf_model):
    """
    Student Workspace — AI Predictor form + personalised recommendations.
    """
    st.markdown("""
    <div class="section-header">
        <h2>📚 Student AI Performance Predictor</h2>
        <p>Adjust the sliders to match your habits, then click Predict.</p>
    </div>
    """, unsafe_allow_html=True)

    col_form, col_result = st.columns([1, 1], gap="large")

    with col_form:
        st.markdown("#### 🎛️ Your Study Profile")

        hours = st.slider(
            "Weekly Study Hours", min_value=1, max_value=44,
            value=20, help="How many hours per week do you study?"
        )
        attendance = st.slider(
            "Attendance (%)", min_value=60, max_value=100,
            value=80, help="What percentage of classes do you attend?"
        )
        sleep = st.slider(
            "Sleep Hours per Night", min_value=4, max_value=10,
            value=7, help="Average sleep per night"
        )
        prev_score = st.slider(
            "Previous Exam Score", min_value=50, max_value=100,
            value=75, help="Score from your last exam"
        )
        tutoring = st.slider(
            "Tutoring Sessions per Month", min_value=0, max_value=8,
            value=1
        )
        activity = st.slider(
            "Physical Activity (hrs/week)", min_value=0, max_value=6,
            value=3
        )

        predict_btn = st.button("🤖  Predict My Performance", use_container_width=True)

    with col_result:
        if predict_btn:
            sample = np.array([[hours, attendance, sleep, prev_score, tutoring, activity]])

            predicted_score = float(reg_model.predict(sample)[0])
            predicted_score = round(max(0.0, min(100.0, predicted_score)), 1)
            predicted_cat   = clf_model.predict(sample)[0]

            # Color coding
            if predicted_cat == "High":
                color, icon, msg = "#27ae60", "🏆", "Excellent — you are on track for top performance!"
            elif predicted_cat == "Medium":
                color, icon, msg = "#f5a623", "📈", "Good — small improvements can move you to High!"
            else:
                color, icon, msg = "#e94560", "⚠️", "At Risk — please take action now."

            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.07); border:2px solid {color};
                        border-radius:16px; padding:28px; text-align:center; margin-bottom:20px;">
                <div style="font-size:3.5rem; margin-bottom:8px;">{icon}</div>
                <div style="font-size:2.8rem; font-weight:800; color:{color};">{predicted_score} / 100</div>
                <div style="font-size:1.1rem; color:#fff; margin:8px 0; font-weight:600;">{predicted_cat} Performance</div>
                <div style="color:#bbb; font-size:0.9rem;">{msg}</div>
            </div>
            """, unsafe_allow_html=True)

            # Gauge chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=predicted_score,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": "Predicted Score", "font": {"color": "#fff", "size": 16}},
                number={"font": {"color": "#fff", "size": 40}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#aaa"},
                    "bar": {"color": color},
                    "bgcolor": "rgba(255,255,255,0.05)",
                    "steps": [
                        {"range": [0,  59], "color": "rgba(233,69,96,0.25)"},
                        {"range": [60, 74], "color": "rgba(245,166,35,0.25)"},
                        {"range": [75,100], "color": "rgba(39,174,96,0.25)"},
                    ],
                    "threshold": {
                        "line": {"color": "#fff", "width": 3},
                        "thickness": 0.75,
                        "value": df["Exam_Score"].mean(),
                    },
                },
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fff",
                height=280,
                margin=dict(t=40, b=0, l=20, r=20),
            )
            st.plotly_chart(fig, use_container_width=True)

            avg = df["Exam_Score"].mean()
            st.caption(f"📊 Dataset average: **{avg:.1f}** | Your prediction: **{predicted_score}** "
                       f"({'above' if predicted_score >= avg else 'below'} average by {abs(predicted_score - avg):.1f} pts)")

        else:
            st.markdown("""
            <div style="text-align:center; padding:60px 20px; color:#666;">
                <div style="font-size:4rem;">🎯</div>
                <p style="margin-top:12px; font-size:1rem;">
                    Set your study habits on the left<br>and click <strong style="color:#f5a623;">Predict</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ── Recommendations ──────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <h2>💡 Personalised Study Recommendations</h2>
        <p>Rule-based engine — upgrade path to LMSYS / LM Arena API is documented in source code.</p>
    </div>
    """, unsafe_allow_html=True)

    tips = generate_recommendations(hours, attendance, sleep, prev_score, tutoring, activity)
    cols = st.columns(2)
    for i, (label, tip) in enumerate(tips):
        with cols[i % 2]:
            st.markdown(f"""
            <div class="role-card">
                <h3>{label}</h3>
                <p>{tip}</p>
            </div>
            """, unsafe_allow_html=True)


def show_teacher_view(df):
    """
    Teacher & School Admin dashboard — metrics, Plotly charts, at-risk tracker.
    """
    # ── KPI Metrics ──────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-header">
        <h2>🏫 School Analytics Dashboard</h2>
        <p>Real-time insights across 6,607 student records from the Kaggle dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    at_risk_df = df[df["Exam_Score"] < 60]
    avg_score   = df["Exam_Score"].mean()
    high_count  = (df["Exam_Score"] >= 75).sum()
    avg_attend  = df["Attendance"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📊 Average Score",      f"{avg_score:.1f}",  f"±{df['Exam_Score'].std():.1f} std")
    c2.metric("⚠️ At-Risk Students",   f"{len(at_risk_df)}", f"{len(at_risk_df)/len(df)*100:.1f}% of total", delta_color="inverse")
    c3.metric("🏆 High Performers",    f"{high_count:,}",    f"{high_count/len(df)*100:.1f}% scored 75+")
    c4.metric("🎓 Avg Attendance",     f"{avg_attend:.1f}%", "target: ≥90%")

    st.markdown("---")

    # ── Charts row 1 ─────────────────────────────────────────────────────────
    tab_charts, tab_risk, tab_compare = st.tabs(
        ["📈 Charts & Distributions", "⚠️ At-Risk Tracker", "🔬 Factor Comparison"]
    )

    with tab_charts:
        col_a, col_b = st.columns(2)

        with col_a:
            fig_hist = px.histogram(
                df, x="Exam_Score", nbins=40,
                color_discrete_sequence=["#e94560"],
                title="Exam Score Distribution",
                labels={"Exam_Score": "Score", "count": "Students"},
            )
            fig_hist.add_vline(
                x=avg_score, line_dash="dash", line_color="#f5a623",
                annotation_text=f"Mean: {avg_score:.1f}",
                annotation_font_color="#f5a623",
            )
            fig_hist.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fff",
                title_font_color="#f5a623",
                bargap=0.05,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            fig_scatter = px.scatter(
                df.sample(min(1500, len(df)), random_state=42),
                x="Hours_Studied", y="Exam_Score",
                color="Exam_Score",
                color_continuous_scale="RdYlGn",
                trendline="ols",
                title="Study Hours vs Exam Score",
                labels={"Hours_Studied": "Weekly Study Hours", "Exam_Score": "Score"},
                opacity=0.65,
            )
            fig_scatter.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fff",
                title_font_color="#f5a623",
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        col_c, col_d = st.columns(2)

        with col_c:
            perf_cats = pd.cut(
                df["Exam_Score"],
                bins=[0, 59, 74, 200],
                labels=["Low (<60)", "Medium (60–74)", "High (75+)"],
                include_lowest=True,
            ).value_counts().reset_index()
            perf_cats.columns = ["Category", "Count"]
            fig_pie = px.pie(
                perf_cats, names="Category", values="Count",
                color="Category",
                color_discrete_map={
                    "Low (<60)":    "#e94560",
                    "Medium (60–74)": "#f5a623",
                    "High (75+)":   "#27ae60",
                },
                title="Performance Category Breakdown",
                hole=0.45,
            )
            fig_pie.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#fff",
                title_font_color="#f5a623",
                legend_font_color="#fff",
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_d:
            avg_by_parent = (
                df.groupby("Parental_Involvement")["Exam_Score"]
                .mean()
                .reset_index()
                .sort_values("Exam_Score")
            )
            fig_bar = px.bar(
                avg_by_parent, x="Exam_Score", y="Parental_Involvement",
                orientation="h",
                color="Exam_Score",
                color_continuous_scale="RdYlGn",
                title="Average Score by Parental Involvement",
                labels={"Exam_Score": "Average Score"},
                text_auto=".1f",
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#fff",
                title_font_color="#f5a623",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    with tab_risk:
        st.markdown(f"""
        <div style="background:rgba(233,69,96,0.15); border:1.5px solid #e94560;
                    border-radius:12px; padding:18px 24px; margin-bottom:20px;">
            <h3 style="color:#e94560; margin:0;">⚠️ At-Risk Student Tracker</h3>
            <p style="color:#ccc; margin:6px 0 0;">
                Flagging <strong style="color:#fff;">{len(at_risk_df)}</strong> students
                with Exam Score &lt; 60 — immediate intervention recommended.
            </p>
        </div>
        """, unsafe_allow_html=True)

        col_risk1, col_risk2 = st.columns(2)
        with col_risk1:
            st.metric("At-Risk Count",       len(at_risk_df))
            st.metric("Avg Study Hours",     f"{at_risk_df['Hours_Studied'].mean():.1f} hrs/wk")
        with col_risk2:
            st.metric("Avg Attendance",      f"{at_risk_df['Attendance'].mean():.1f}%")
            st.metric("Avg Previous Score",  f"{at_risk_df['Previous_Scores'].mean():.1f}")

        show_cols = ["Hours_Studied", "Attendance", "Sleep_Hours",
                     "Previous_Scores", "Motivation_Level", "Exam_Score"]
        st.dataframe(
            at_risk_df[show_cols].sort_values("Exam_Score").reset_index(drop=True),
            use_container_width=True,
            height=380,
        )

        # Plotly scatter for at-risk
        fig_risk = px.scatter(
            at_risk_df,
            x="Hours_Studied", y="Attendance",
            size="Exam_Score", color="Exam_Score",
            color_continuous_scale="Reds_r",
            title="At-Risk Students — Study Hours vs Attendance",
            labels={"Hours_Studied": "Study Hrs/wk", "Attendance": "Attendance %"},
            hover_data=["Exam_Score"],
        )
        fig_risk.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff",
            title_font_color="#f5a623",
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    with tab_compare:
        factor = st.selectbox(
            "Compare average score by:",
            ["Parental_Involvement", "Access_to_Resources", "Motivation_Level",
             "School_Type", "Internet_Access", "Gender", "Teacher_Quality"],
        )
        grouped = df.groupby(factor)["Exam_Score"].mean().reset_index().sort_values("Exam_Score", ascending=False)
        grouped.columns = [factor, "Average Score"]
        fig_cmp = px.bar(
            grouped, x=factor, y="Average Score",
            color="Average Score",
            color_continuous_scale="RdYlGn",
            title=f"Average Exam Score by {factor.replace('_', ' ')}",
            text_auto=".1f",
        )
        fig_cmp.add_hline(
            y=avg_score, line_dash="dot", line_color="#e94560",
            annotation_text=f"Overall avg: {avg_score:.1f}",
            annotation_font_color="#e94560",
        )
        fig_cmp.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff",
            title_font_color="#f5a623",
            xaxis_title=factor.replace("_", " "),
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        # Box plot
        fig_box = px.box(
            df, x=factor, y="Exam_Score",
            color=factor,
            title=f"Score Distribution by {factor.replace('_', ' ')}",
            points="outliers",
        )
        fig_box.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff",
            title_font_color="#f5a623",
            showlegend=False,
        )
        st.plotly_chart(fig_box, use_container_width=True)


def show_admin_view(df):
    """
    System IT Specialist — dataset summary, raw viewer, data integrity, reload.
    """
    st.markdown("""
    <div class="section-header">
        <h2>🛠️ System Administration Panel</h2>
        <p>Dataset management, data integrity checks, and system diagnostics.</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Source tag ────────────────────────────────────────────────────────────
    st.info(
        "📦 **Data Source:** Kaggle — "
        "[Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) "
        "by lainguyn123. 6,607 student records, 20 features.",
        icon="ℹ️",
    )

    tab_summary, tab_raw, tab_integrity = st.tabs(
        ["📊 Dataset Summary", "🗄️ Raw Data Viewer", "🔍 Data Integrity"]
    )

    with tab_summary:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records",   f"{len(df):,}")
        c2.metric("Total Features",  f"{len(df.columns)}")
        c3.metric("Numeric Cols",    f"{len(df.select_dtypes(include=np.number).columns)}")
        c4.metric("Categorical Cols", f"{len(df.select_dtypes(include=['object','string']).columns)}")

        st.markdown("#### Descriptive Statistics")
        st.dataframe(df.describe().round(2), use_container_width=True)

        st.markdown("#### Column Data Types")
        dtype_df = pd.DataFrame({
            "Column":    df.columns,
            "Dtype":     [str(d) for d in df.dtypes],
            "Non-Null":  df.count().values,
            "Unique":    [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.markdown("#### Score Distribution by Feature")
        feat = st.selectbox("Select feature for heatmap correlation:", FEATURE_COLS)
        fig_corr = px.scatter(
            df.sample(min(2000, len(df)), random_state=1),
            x=feat, y="Exam_Score",
            trendline="ols",
            color="Exam_Score",
            color_continuous_scale="Viridis",
            title=f"{feat.replace('_',' ')} vs Exam Score",
        )
        fig_corr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff",
            title_font_color="#f5a623",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab_raw:
        st.markdown("#### 📋 Raw Dataset Viewer")
        n_rows = st.slider("Rows to display", 10, 200, 50, step=10)
        search_col = st.selectbox("Filter column:", ["(none)"] + list(df.columns))
        if search_col != "(none)":
            search_val = st.text_input(f"Show rows where {search_col} contains:")
            if search_val:
                filtered = df[df[search_col].astype(str).str.contains(search_val, case=False, na=False)]
                st.caption(f"Showing {min(n_rows, len(filtered))} of {len(filtered)} matching rows")
                st.dataframe(filtered.head(n_rows), use_container_width=True, height=450)
            else:
                st.dataframe(df.head(n_rows), use_container_width=True, height=450)
        else:
            st.dataframe(df.head(n_rows), use_container_width=True, height=450)

    with tab_integrity:
        st.markdown("#### 🔍 Data Integrity Report")

        # Missing values
        missing = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        integrity_df = pd.DataFrame({
            "Column":      df.columns,
            "Missing":     missing.values,
            "Missing %":   missing_pct.values,
            "Status":      ["✅ Clean" if m == 0 else "⚠️ Has nulls" for m in missing.values],
        })
        st.dataframe(integrity_df, use_container_width=True, hide_index=True)

        total_missing = missing.sum()
        if total_missing == 0:
            st.success("✅ No missing values detected in the loaded dataset.")
        else:
            st.warning(f"⚠️ {total_missing} missing values detected across {(missing > 0).sum()} columns.")

        # Duplicate check
        dupes = df.duplicated().sum()
        if dupes == 0:
            st.success("✅ No duplicate rows detected.")
        else:
            st.warning(f"⚠️ {dupes} duplicate rows found.")

        # Outlier summary
        st.markdown("#### Outlier Detection (Exam Score)")
        q1 = df["Exam_Score"].quantile(0.25)
        q3 = df["Exam_Score"].quantile(0.75)
        iqr = q3 - q1
        outliers = df[(df["Exam_Score"] < q1 - 1.5*iqr) | (df["Exam_Score"] > q3 + 1.5*iqr)]
        st.metric("Outlier Rows (IQR method)", len(outliers))

        fig_box_admin = px.box(
            df, y="Exam_Score", points="outliers",
            color_discrete_sequence=["#e94560"],
            title="Exam Score Box Plot (Outlier Detection)",
        )
        fig_box_admin.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#fff",
            title_font_color="#f5a623",
        )
        st.plotly_chart(fig_box_admin, use_container_width=True)

        # ── Mock reload button ─────────────────────────────────────────────
        st.markdown("---")
        st.markdown("#### 🔄 Data Re-ingestion")
        if st.button("🔄  Mock Reload / Re-ingest Dataset", use_container_width=False):
            # Clear the cache and force re-load on next access
            load_data.clear()
            train_models.clear()
            st.session_state["dataset_hash"] = st.session_state.get("dataset_hash", 0) + 1
            st.success("✅ Cache cleared. Dataset will be reloaded and models retrained on next interaction.")
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# LANDING PAGE — SDG section + login gateway
# ─────────────────────────────────────────────────────────────────────────────

def show_landing():
    """Renders the landing page with strategic vision pillars and login form."""

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:20px 0 36px;">
        <div style="display:inline-block; background:linear-gradient(90deg,#e94560,#f5a623);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    font-size:2.8rem; font-weight:800; letter-spacing:-1px; line-height:1.15;">
            AI Student Performance Assistant
        </div>
        <p style="color:#94a3b8; font-size:1.05rem; max-width:620px; margin:12px auto 0;
                  line-height:1.7; font-weight:400;">
            A machine-learning platform that predicts academic outcomes, surfaces at-risk
            learners, and delivers personalised guidance — aligned with
            <span style="color:#f5a623; font-weight:600;">SDG 4: Quality Education</span>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Strategic Pillars — interactive expanders ─────────────────────────────
    st.markdown("""
    <div style="border-left:4px solid #e94560; padding-left:14px; margin:0 0 18px;">
        <span style="color:#f5a623; font-size:0.78rem; font-weight:700; letter-spacing:2px;
                     text-transform:uppercase;">Global Strategic Vision</span>
        <div style="color:#fff; font-size:1.18rem; font-weight:700; margin-top:2px;">
            Three Pillars of Educational Transformation
        </div>
        <div style="color:#94a3b8; font-size:0.88rem;">Click any pillar below to expand</div>
    </div>
    """, unsafe_allow_html=True)

    with st.expander("🌍  UN SDG 4 — Quality Education"):
        c_left, c_right = st.columns([2, 1])
        with c_left:
            st.markdown("""
            **Sustainable Development Goal 4** targets inclusive, equitable, quality education
            and lifelong learning for all by 2030.

            This assistant directly supports SDG 4 by:
            - **Identifying at-risk students early** before they fall irreversibly behind
            - Providing **personalised AI-driven learning pathways** at scale
            - Equipping educators with **predictive analytics** to allocate support efficiently
            - Bridging the equity gap by delivering expert-level guidance to every student

            > *"Education is the most powerful weapon which you can use to change the world."*
            """)
        with c_right:
            st.metric("SDG Target", "4.1", "Completion by 2030")
            st.metric("Students Analysed", "6,607", "Kaggle dataset")

    with st.expander("🚀  Vision 2030 — Digital Knowledge Economy"):
        c_left, c_right = st.columns([2, 1])
        with c_left:
            st.markdown("""
            **Vision 2030** aims to build a digital, knowledge-based economy by upgrading
            national workforce capabilities and reducing dependency on traditional structures.

            This platform operationalises Vision 2030 by:
            - **Forecasting student outcomes** with 97%+ classifier accuracy
            - **Dynamically flagging risk factors** so institutions can act early
            - Empowering educators to **allocate resources with data-driven precision**
            - Cultivating the skilled, adaptable graduates that a knowledge economy demands

            Education is the engine — AI is the accelerator.
            """)
        with c_right:
            st.metric("Model Accuracy", "97.5%", "Random Forest Classifier")
            st.metric("Risk Detection", "Real-time", "Score threshold < 60")

    with st.expander("🔮  Vision 2035 — AI-Driven Education Quality Assurance"):
        c_left, c_right = st.columns([2, 1])
        with c_left:
            st.markdown("""
            **Vision 2035** advances digital transformation in education through AI predictive
            modelling for educational quality assurance at the national level.

            This assistant is a working prototype of that future:
            - **Random Forest ML** predicts exam scores to within 2.25 points RMSE
            - **At-risk learners are flagged in real time**, enabling targeted intervention
            - **Personalised recommendations** are mapped to LMSYS / LM Arena AI APIs
              for future live language model integration
            - Connecting student-level risk factors to national milestones ensures
              **no learner is left behind**

            This closes the loop between individual success and national transformation.
            """)
        with c_right:
            st.metric("Regression RMSE", "2.25 pts", "High precision")
            st.metric("Features Used", "6 inputs", "Habits & attendance")

    st.markdown("<div style='margin:28px 0 0;'></div>", unsafe_allow_html=True)

    # ── Login + Credentials ───────────────────────────────────────────────────
    login_col, gap_col, info_col = st.columns([5, 1, 4])

    with login_col:
        # Card header
        st.markdown("""
        <div style="margin-bottom:6px;">
            <span style="color:#f5a623; font-size:0.75rem; font-weight:700;
                         letter-spacing:2px; text-transform:uppercase;">Secure Access</span>
            <div style="color:#ffffff; font-size:1.45rem; font-weight:700;
                        margin-top:2px; margin-bottom:20px;">
                Sign In to Your Portal
            </div>
        </div>
        """, unsafe_allow_html=True)

        role_label = st.selectbox(
            "Portal",
            options=[v["label"] for v in CREDENTIALS.values()],
            index=0,
        )
        username = st.text_input(
            "Username",
            placeholder="Enter your username",
            label_visibility="visible",
        )
        password = st.text_input(
            "Password",
            type="password",
            placeholder="Enter your password",
            label_visibility="visible",
        )

        st.markdown("<div style='margin-top:6px;'></div>", unsafe_allow_html=True)
        login_btn = st.button("Sign In", use_container_width=True)

        if login_btn:
            matched_key = next(
                (k for k, v in CREDENTIALS.items() if v["label"] == role_label), None
            )
            if (matched_key and
                    username.strip().lower() == matched_key and
                    password == CREDENTIALS[matched_key]["password"]):
                st.session_state["authenticated"] = True
                st.session_state["role"]          = matched_key
                st.session_state["role_label"]    = role_label
                st.rerun()
            else:
                st.error("Incorrect credentials. Verify your username, password, and selected portal.")

    with info_col:
        # Collapsed credentials vault
        st.markdown("""
        <div style="margin-bottom:6px;">
            <span style="color:#f5a623; font-size:0.75rem; font-weight:700;
                         letter-spacing:2px; text-transform:uppercase;">Access Control</span>
            <div style="color:#ffffff; font-size:1.45rem; font-weight:700;
                        margin-top:2px; margin-bottom:20px;">
                Portal Directory
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Role summary cards — no raw credentials shown
        role_descriptions = {
            "student": ("Student Workspace",     "AI score predictor, study habit analysis, personalised recommendations."),
            "teacher": ("Teacher & School Admin", "Analytics dashboard, Plotly charts, at-risk student tracker."),
            "admin":   ("System IT Specialist",   "Dataset management, data integrity checks, model diagnostics."),
        }
        for key, (label, description) in role_descriptions.items():
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.05); border:1px solid rgba(233,69,96,0.3);
                        border-radius:10px; padding:14px 18px; margin-bottom:10px;">
                <div style="color:#f5a623; font-size:0.82rem; font-weight:700;
                             text-transform:uppercase; letter-spacing:1px; margin-bottom:4px;">
                    {label}
                </div>
                <div style="color:#cbd5e1; font-size:0.88rem; line-height:1.5;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("🔑  View Access Credentials"):
            for key, val in CREDENTIALS.items():
                st.markdown(f"""
                <div style="background:rgba(0,0,0,0.25); border-radius:8px;
                            padding:12px 16px; margin-bottom:8px;">
                    <div style="color:#f5a623; font-weight:700; font-size:0.9rem;
                                margin-bottom:6px;">{val['label']}</div>
                    <div style="display:flex; gap:16px;">
                        <span style="color:#94a3b8; font-size:0.82rem;">User</span>
                        <code style="color:#38bdf8; font-size:0.88rem;">{key}</code>
                        <span style="color:#94a3b8; font-size:0.82rem; margin-left:8px;">Pass</span>
                        <code style="color:#38bdf8; font-size:0.88rem;">{val['password']}</code>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; color:#475569; font-size:0.78rem;
                padding:36px 0 12px; border-top:1px solid rgba(255,255,255,0.06); margin-top:40px;">
        AI Student Performance Assistant &nbsp;&middot;&nbsp;
        Kaggle: StudentPerformanceFactors &nbsp;&middot;&nbsp;
        SDG 4 &nbsp;&middot;&nbsp; Vision 2030 &nbsp;&middot;&nbsp; Vision 2035 &nbsp;&middot;&nbsp;
        scikit-learn · Plotly · Streamlit
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR (shown only when authenticated)
# ─────────────────────────────────────────────────────────────────────────────

def render_sidebar(role, role_label, rmse, acc):
    with st.sidebar:
        cred = CREDENTIALS[role]
        st.markdown(f"""
        <div style="text-align:center; padding:16px 0 10px;">
            <div style="font-size:2.8rem;">{cred['emoji']}</div>
            <h3 style="color:#f5a623; margin:6px 0 2px;">{role_label}</h3>
            <p style="color:#888; font-size:0.82rem; margin:0;">Signed in as <strong>{role}</strong></p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        st.markdown("#### 🤖 Model Performance")
        st.metric("Regressor RMSE",  f"{rmse:.2f} pts")
        st.metric("Classifier Acc",  f"{acc*100:.1f}%")

        st.markdown("---")

        st.markdown("#### 📦 Dataset")
        st.markdown("**Source:** Kaggle  \n`StudentPerformanceFactors.csv`")
        st.markdown("**Records:** 6,607 students  \n**Features:** 20 columns")
        st.markdown("**ML Model:** Random Forest")

        st.markdown("---")

        if st.button("🚪  Sign Out", use_container_width=True):
            for key in ["authenticated", "role", "role_label", "dataset_hash"]:
                st.session_state.pop(key, None)
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # Initialise session state keys
    if "authenticated" not in st.session_state:
        st.session_state["authenticated"] = False
    if "dataset_hash" not in st.session_state:
        st.session_state["dataset_hash"] = 0

    if not st.session_state["authenticated"]:
        show_landing()
        return

    # ── Authenticated — load data & models ───────────────────────────────────
    with st.spinner("Loading dataset and training models…"):
        df              = load_data()
        reg, clf, rmse, acc = train_models(st.session_state["dataset_hash"])

    role       = st.session_state["role"]
    role_label = st.session_state["role_label"]

    render_sidebar(role, role_label, rmse, acc)

    # ── Route to correct view ────────────────────────────────────────────────
    if role == "student":
        show_student_view(df, reg, clf)
    elif role == "teacher":
        show_teacher_view(df)
    elif role == "admin":
        show_admin_view(df)


if __name__ == "__main__":
    main()
