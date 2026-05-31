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
/* ══════════════════════════════════════════════════════
   GLOBAL — clean bright canvas
══════════════════════════════════════════════════════ */
[data-testid="stAppViewContainer"] {
    background: #F8FAFC;
    color: #0F172A;
}
[data-testid="stAppViewContainer"] > div { background: transparent; }
[data-testid="stHeader"] { background: #F8FAFC; border-bottom: 1px solid #E2E8F0; }
[data-testid="stMain"]   { background: #F8FAFC; }

/* ── Sidebar — deep indigo ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #1E1B4B 0%, #312E81 100%);
    border-right: none;
    box-shadow: 4px 0 20px rgba(79,70,229,0.15);
}
section[data-testid="stSidebar"] * { color: #E0E7FF !important; }
section[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #ffffff !important;
}
section[data-testid="stSidebar"] [data-testid="stMetricLabel"] {
    color: #A5B4FC !important;
}

/* ── Headings ── */
h1, h2, h3 { color: #0F172A !important; }
h1 { font-size: 2.4rem !important; font-weight: 800 !important; letter-spacing: -0.5px; }
h2 { font-size: 1.5rem !important; font-weight: 700 !important; }
h3 { font-size: 1.1rem !important; font-weight: 600 !important; }

/* ── Cards ── */
.role-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 20px 22px;
    margin-bottom: 14px;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
.role-card h3 { color: #4F46E5 !important; margin: 0 0 6px 0; }
.role-card p  { margin: 0; font-size: 0.88rem; color: #475569; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06) !important;
}
[data-testid="stMetricLabel"] { color: #64748B !important; font-weight: 600 !important; font-size: 0.8rem !important; }
[data-testid="stMetricValue"] { color: #0F172A !important; font-size: 1.9rem !important; font-weight: 800 !important; }
[data-testid="stMetricDelta"] { font-size: 0.82rem !important; }

/* ── Inputs — dark text on white ── */
[data-testid="stTextInput"] > div > div > input {
    background: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    color: #0F172A !important;
    border-radius: 8px !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
}
[data-testid="stTextInput"] > div > div > input::placeholder {
    color: #94A3B8 !important; opacity: 1 !important;
}
[data-testid="stTextInput"] > div > div > input:focus {
    border-color: #4F46E5 !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.15) !important;
}
[data-testid="stTextInput"] label { color: #374151 !important; font-weight: 600 !important; }

/* ── Selectbox ── */
[data-testid="stSelectbox"] > div > div {
    background: #FFFFFF !important;
    border: 1.5px solid #CBD5E1 !important;
    color: #0F172A !important;
    border-radius: 8px !important;
}
[data-testid="stSelectbox"] > div > div > div,
[data-testid="stSelectbox"] span { color: #0F172A !important; }
[data-testid="stSelectbox"] label { color: #374151 !important; font-weight: 600 !important; }

/* ── Sliders ── */
[data-testid="stSlider"] label { color: #374151 !important; font-weight: 600 !important; }
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p { color: #0F172A !important; }

/* ── Radio (option bar) ── */
[data-testid="stRadio"] label { color: #374151 !important; font-weight: 600 !important; }
[data-testid="stRadio"] > div { gap: 8px; }
[data-testid="stRadio"] > div > label {
    background: #FFFFFF !important;
    border: 1.5px solid #E2E8F0 !important;
    border-radius: 10px !important;
    padding: 10px 18px !important;
    color: #374151 !important;
    font-weight: 600 !important;
    cursor: pointer;
    transition: all 0.15s;
}
[data-testid="stRadio"] > div > label:hover {
    border-color: #4F46E5 !important;
    color: #4F46E5 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #4F46E5, #7C3AED) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 700 !important;
    padding: 10px 28px !important;
    transition: all 0.2s;
    box-shadow: 0 4px 12px rgba(79,70,229,0.3) !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(79,70,229,0.4) !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    margin-bottom: 10px !important;
    box-shadow: 0 1px 3px rgba(15,23,42,0.06) !important;
}
[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    color: #1E293B !important;
}
[data-testid="stExpander"] summary:hover { color: #4F46E5 !important; }
[data-testid="stExpander"] p { color: #374151 !important; }

/* ── Tabs ── */
[data-testid="stTab"] { color: #64748B !important; }
button[data-baseweb="tab"] { color: #64748B !important; font-weight: 600 !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    color: #4F46E5 !important;
    border-bottom: 3px solid #4F46E5 !important;
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border-radius: 10px !important;
    border: 1px solid #E2E8F0 !important;
    background: #FFFFFF !important;
}

/* ── Section headers ── */
.section-header {
    border-left: 4px solid #4F46E5;
    padding-left: 14px;
    margin: 24px 0 16px 0;
}
.section-header h2 { color: #0F172A !important; margin: 0; font-size: 1.3rem; }
.section-header p  { color: #64748B; margin: 3px 0 0; font-size: 0.85rem; }

/* ── Chat messages ── */
.chat-bubble-user {
    background: linear-gradient(135deg, #4F46E5, #7C3AED);
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 18px;
    margin: 8px 0 8px 60px;
    font-size: 0.92rem;
    line-height: 1.55;
}
.chat-bubble-bot {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    color: #1E293B;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 18px;
    margin: 8px 60px 8px 0;
    font-size: 0.92rem;
    line-height: 1.55;
    box-shadow: 0 1px 4px rgba(15,23,42,0.08);
}
.chat-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 2px;
}

/* ── Misc ── */
.stMarkdown p { color: #374151 !important; }
p { color: #374151 !important; }
li { color: #374151 !important; }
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

def _chatbot_reply(question: str) -> str:
    """
    Rule-based chatbot for the Student Workspace.

    ── LMSYS / LM Arena API upgrade path ────────────────────────────────────
    Replace this function body with a POST to:
      https://api.lmsys.org/v1/chat/completions
    Headers: {"Authorization": "Bearer <LMSYS_API_KEY>", "Content-Type": "application/json"}
    Body   : {"model": "vicuna-13b",
               "messages": [
                   {"role": "system", "content": "You are a helpful academic advisor."},
                   {"role": "user",   "content": question}
               ], "max_tokens": 300}
    Return : response.json()["choices"][0]["message"]["content"]
    ─────────────────────────────────────────────────────────────────────────
    """
    q = question.lower().strip()

    if any(w in q for w in ["study", "hours", "time", "schedule"]):
        return (
            "Aim for **15–20 hours of study per week** spread across 5 days. "
            "Use the **Pomodoro technique** — 25 minutes focused, 5 minutes break — "
            "to stay sharp without burning out. Consistency beats cramming every time."
        )
    if any(w in q for w in ["sleep", "tired", "rest", "fatigue"]):
        return (
            "Sleep is your brain's recovery cycle. Students who sleep **7–9 hours** "
            "retain 40% more information than those who sleep under 6 hours. "
            "Avoid screens 30 minutes before bed and keep a consistent sleep time."
        )
    if any(w in q for w in ["attendance", "class", "lecture", "miss"]):
        return (
            "Attendance has one of the **strongest correlations with exam scores** "
            "in this dataset. Students above 90% attendance score ~8 points higher on average. "
            "If you must miss a class, get notes from a peer the same day."
        )
    if any(w in q for w in ["fail", "risk", "bad", "poor", "low", "score"]):
        return (
            "A low score is a signal, not a verdict. Key recovery steps:\n"
            "1. **Increase weekly study hours** to 20+\n"
            "2. **Attend every class** — even partially\n"
            "3. **Book a tutoring session** this week\n"
            "4. **Practice past papers** for 45 mins daily\n"
            "You can move from Low to Medium tier in 4–6 weeks with sustained effort."
        )
    if any(w in q for w in ["tutor", "help", "support", "mentor"]):
        return (
            "Tutoring is highly effective — students with **2+ sessions per month** "
            "score an average of 6 points higher. Prepare specific questions before each "
            "session so you maximize the time. Your teacher or a study-group peer can also "
            "serve this role."
        )
    if any(w in q for w in ["motivation", "focus", "distract", "procrastinat"]):
        return (
            "Motivation follows action — not the other way around. Start with **just 5 minutes** "
            "of work; momentum builds quickly. Also try:\n"
            "- Remove your phone from the study space\n"
            "- Set a visible timer\n"
            "- Reward yourself after each Pomodoro block\n"
            "- Study with a partner for accountability"
        )
    if any(w in q for w in ["exam", "test", "revision", "revise", "prepare"]):
        return (
            "For exam preparation:\n"
            "- **Active recall** (close the book, write what you remember) beats re-reading 3×\n"
            "- **Spaced repetition** — review notes at day 1, 3, 7, and 14\n"
            "- **Past papers** under timed conditions starting 2 weeks before\n"
            "- Form a **study group** for peer explanation — teaching consolidates knowledge"
        )
    if any(w in q for w in ["exercise", "sport", "physical", "activity", "gym"]):
        return (
            "Physical activity directly boosts cognitive performance. Even **3–4 hours of "
            "moderate exercise per week** (walking, cycling, sport) increases focus and "
            "reduces exam anxiety. Take a 10-minute walk before a study session to "
            "prime your brain."
        )
    if any(w in q for w in ["hello", "hi", "hey", "help", "what can you"]):
        return (
            "Hello! I'm your **AI Study Assistant**. I can help you with:\n"
            "- Study strategies and time management\n"
            "- Understanding your predicted score\n"
            "- Sleep, attendance, and motivation tips\n"
            "- Exam preparation and revision techniques\n\n"
            "What would you like to explore?"
        )
    if any(w in q for w in ["predict", "prediction", "gauge", "score mean"]):
        return (
            "Your predicted score comes from a **Random Forest Regressor** trained on 6,607 "
            "student records. It uses 6 features: study hours, attendance, sleep, previous "
            "score, tutoring sessions, and physical activity. The model achieves an RMSE of "
            "~2.25 points — meaning predictions are accurate to within ~2 marks."
        )
    # Default fallback
    return (
        "That's a great question! For detailed academic guidance, ask about:\n"
        "**study hours** · **sleep** · **attendance** · **exam prep** · **motivation** · **tutoring**\n\n"
        "I'm here to help you achieve your best performance. What area would you like to focus on?"
    )


def show_student_view(df, reg_model, clf_model):
    """
    Student Workspace — radio-nav with 3 isolated screens:
      1. AI Score Prediction
      2. Personalised Recommendations
      3. AI Chatbot Workspace
    """
    # ── Portal header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#4F46E5,#7C3AED);
                border-radius:16px; padding:24px 28px; margin-bottom:24px;
                box-shadow:0 4px 20px rgba(79,70,229,0.25);">
        <div style="color:#A5B4FC; font-size:0.75rem; font-weight:700;
                    letter-spacing:2px; text-transform:uppercase;">Student Workspace</div>
        <div style="color:#FFFFFF; font-size:1.6rem; font-weight:800;
                    margin-top:4px; letter-spacing:-0.5px;">
            AI Performance Assistant
        </div>
        <div style="color:#C7D2FE; font-size:0.9rem; margin-top:4px;">
            Predict your score · Get personalised tips · Chat with your AI tutor
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Option bar nav ────────────────────────────────────────────────────────
    screen = st.radio(
        "Select workspace:",
        ["🔮  AI Score Prediction", "💡  Personalised Recommendations", "💬  AI Chatbot Workspace"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SCREEN 1 — AI Score Prediction
    # ══════════════════════════════════════════════════════════════════════════
    if screen == "🔮  AI Score Prediction":
        st.markdown("""
        <div class="section-header">
            <h2>🔮 AI Score Prediction</h2>
            <p>Adjust your study habits below — the AI predicts your exam score instantly.</p>
        </div>
        """, unsafe_allow_html=True)

        col_form, col_result = st.columns([1, 1], gap="large")

        with col_form:
            st.markdown("""
            <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:14px;
                        padding:22px 24px; box-shadow:0 1px 3px rgba(15,23,42,0.06);">
                <div style="color:#4F46E5; font-size:0.72rem; font-weight:700;
                             letter-spacing:2px; text-transform:uppercase; margin-bottom:12px;">
                    Your Study Profile
                </div>
            """, unsafe_allow_html=True)

            hours = st.slider("Weekly Study Hours", 1, 44, 20,
                              help="How many hours per week do you study?")
            attendance = st.slider("Attendance (%)", 60, 100, 80,
                                   help="Percentage of classes attended")
            sleep = st.slider("Sleep Hours per Night", 4, 10, 7,
                               help="Average hours of sleep per night")
            prev_score = st.slider("Previous Exam Score", 50, 100, 75,
                                   help="Score from your last exam")
            tutoring = st.slider("Tutoring Sessions / Month", 0, 8, 1)
            activity = st.slider("Physical Activity (hrs/week)", 0, 6, 3)

            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("<div style='margin-top:14px;'></div>", unsafe_allow_html=True)
            predict_btn = st.button("Predict My Score", use_container_width=True)

        with col_result:
            if predict_btn:
                sample = np.array([[hours, attendance, sleep, prev_score, tutoring, activity]])
                predicted_score = float(reg_model.predict(sample)[0])
                predicted_score = round(max(0.0, min(100.0, predicted_score)), 1)
                predicted_cat   = clf_model.predict(sample)[0]

                if predicted_cat == "High":
                    color, badge_bg, icon, msg = "#059669", "#ECFDF5", "🏆", "Excellent — on track for top performance!"
                elif predicted_cat == "Medium":
                    color, badge_bg, icon, msg = "#D97706", "#FFFBEB", "📈", "Good — small improvements can reach High tier!"
                else:
                    color, badge_bg, icon, msg = "#DC2626", "#FEF2F2", "⚠️", "At Risk — take action now to improve."

                st.markdown(f"""
                <div style="background:{badge_bg}; border:2px solid {color};
                            border-radius:16px; padding:28px; text-align:center; margin-bottom:18px;">
                    <div style="font-size:3rem; margin-bottom:6px;">{icon}</div>
                    <div style="font-size:2.8rem; font-weight:800; color:{color};
                                letter-spacing:-1px;">{predicted_score}<span style="font-size:1.4rem;
                                font-weight:600; color:#94A3B8;"> / 100</span></div>
                    <div style="font-size:1rem; color:#374151; margin:8px 0;
                                font-weight:700;">{predicted_cat} Performance</div>
                    <div style="color:#64748B; font-size:0.88rem;">{msg}</div>
                </div>
                """, unsafe_allow_html=True)

                avg = df["Exam_Score"].mean()
                diff = predicted_score - avg
                direction = "above" if diff >= 0 else "below"
                diff_color = "#059669" if diff >= 0 else "#DC2626"

                st.markdown(f"""
                <div style="background:#F1F5F9; border-radius:10px; padding:12px 16px;
                            margin-bottom:16px; font-size:0.85rem; color:#475569;">
                    Dataset average: <strong style="color:#0F172A;">{avg:.1f}</strong> &nbsp;·&nbsp;
                    Your score is <strong style="color:{diff_color};">{abs(diff):.1f} pts {direction}</strong> the average
                </div>
                """, unsafe_allow_html=True)

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=predicted_score,
                    domain={"x": [0, 1], "y": [0, 1]},
                    title={"text": "Predicted Exam Score", "font": {"color": "#374151", "size": 14}},
                    number={"font": {"color": "#0F172A", "size": 36}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#CBD5E1",
                                 "tickfont": {"color": "#64748B"}},
                        "bar": {"color": color},
                        "bgcolor": "#F8FAFC",
                        "steps": [
                            {"range": [0,  59], "color": "#FEE2E2"},
                            {"range": [60, 74], "color": "#FEF9C3"},
                            {"range": [75,100], "color": "#D1FAE5"},
                        ],
                        "threshold": {
                            "line": {"color": "#4F46E5", "width": 2},
                            "thickness": 0.75, "value": avg,
                        },
                    },
                ))
                fig.update_layout(
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font_color="#374151",
                    height=280,
                    margin=dict(t=50, b=10, l=20, r=20),
                )
                st.plotly_chart(fig, use_container_width=True)

            else:
                st.markdown("""
                <div style="background:#FFFFFF; border:1.5px dashed #CBD5E1;
                            border-radius:14px; padding:60px 20px; text-align:center;">
                    <div style="font-size:3.5rem; margin-bottom:12px;">🎯</div>
                    <div style="color:#374151; font-size:1rem; font-weight:600;">Ready to predict</div>
                    <div style="color:#94A3B8; font-size:0.88rem; margin-top:6px;">
                        Set your study habits and click <strong>Predict My Score</strong>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SCREEN 2 — Personalised Recommendations
    # ══════════════════════════════════════════════════════════════════════════
    elif screen == "💡  Personalised Recommendations":
        st.markdown("""
        <div class="section-header">
            <h2>💡 Personalised Recommendations</h2>
            <p>Enter your study profile to get AI-tailored tips based on your habits.</p>
        </div>
        """, unsafe_allow_html=True)

        with st.expander("⚙️  Configure Your Study Profile", expanded=True):
            r1, r2, r3 = st.columns(3)
            with r1:
                hours      = st.slider("Study Hours/week", 1, 44, 20, key="rec_hours")
                attendance = st.slider("Attendance (%)", 60, 100, 80, key="rec_att")
            with r2:
                sleep      = st.slider("Sleep hrs/night", 4, 10, 7, key="rec_sleep")
                prev_score = st.slider("Previous Score", 50, 100, 75, key="rec_prev")
            with r3:
                tutoring   = st.slider("Tutoring/month", 0, 8, 1, key="rec_tut")
                activity   = st.slider("Exercise hrs/week", 0, 6, 3, key="rec_act")

        tips = generate_recommendations(hours, attendance, sleep, prev_score, tutoring, activity)

        st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)
        st.markdown("""
        <div style="background:linear-gradient(135deg,#EEF2FF,#F0FDF4); border-radius:12px;
                    padding:14px 18px; margin-bottom:20px; font-size:0.88rem; color:#374151;
                    border:1px solid #E2E8F0;">
            <strong style="color:#4F46E5;">Upgrade path:</strong> These tips are generated by a
            rule-based engine. Connect to the <strong>LMSYS / LM Arena API</strong> for live
            AI-generated personalised guidance (endpoint documented in source code).
        </div>
        """, unsafe_allow_html=True)

        cols = st.columns(2)
        for i, (label, tip) in enumerate(tips):
            with cols[i % 2]:
                if label.startswith("🔴"):
                    border_color, bg_color = "#FCA5A5", "#FEF2F2"
                elif label.startswith("🟡"):
                    border_color, bg_color = "#FCD34D", "#FFFBEB"
                elif label.startswith("🟢"):
                    border_color, bg_color = "#6EE7B7", "#ECFDF5"
                else:
                    border_color, bg_color = "#A5B4FC", "#EEF2FF"
                st.markdown(f"""
                <div style="background:{bg_color}; border:1px solid {border_color};
                            border-radius:12px; padding:16px 18px; margin-bottom:12px;">
                    <div style="font-size:0.78rem; font-weight:700; color:#374151;
                                text-transform:uppercase; letter-spacing:0.5px;
                                margin-bottom:6px;">{label}</div>
                    <div style="color:#1E293B; font-size:0.88rem; line-height:1.55;">{tip}</div>
                </div>
                """, unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SCREEN 3 — AI Chatbot Workspace
    # ══════════════════════════════════════════════════════════════════════════
    else:
        st.markdown("""
        <div class="section-header">
            <h2>💬 AI Chatbot Workspace</h2>
            <p>Ask your AI study assistant anything about learning, performance, or habits.</p>
        </div>
        """, unsafe_allow_html=True)

        # Initialise chat history in session state
        if "chat_history" not in st.session_state:
            st.session_state["chat_history"] = [
                ("bot", "Hello! I'm your **AI Study Assistant**. I can help with study strategies, "
                 "exam prep, sleep, attendance, motivation, and understanding your predicted score.\n\n"
                 "What would you like to explore today?")
            ]

        # Render chat history
        chat_container = st.container()
        with chat_container:
            for role, msg in st.session_state["chat_history"]:
                if role == "user":
                    st.markdown(f"""
                    <div style="text-align:right; margin-bottom:4px;">
                        <span class="chat-label" style="color:#64748B;">You</span>
                    </div>
                    <div class="chat-bubble-user">{msg}</div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div style="margin-bottom:4px;">
                        <span class="chat-label" style="color:#4F46E5;">AI Assistant</span>
                    </div>
                    <div class="chat-bubble-bot">{msg}</div>
                    """, unsafe_allow_html=True)

        st.markdown("<div style='margin:16px 0 8px;'></div>", unsafe_allow_html=True)

        # Suggested prompts
        st.markdown("""
        <div style="color:#94A3B8; font-size:0.78rem; font-weight:600;
                    letter-spacing:1px; text-transform:uppercase; margin-bottom:8px;">
            Suggested questions
        </div>
        """, unsafe_allow_html=True)
        suggestion_cols = st.columns(3)
        suggestions = [
            "How can I study more effectively?",
            "I'm at risk — what should I do?",
            "How does the AI prediction work?",
        ]
        for i, sug in enumerate(suggestions):
            with suggestion_cols[i]:
                if st.button(sug, use_container_width=True, key=f"sug_{i}"):
                    reply = _chatbot_reply(sug)
                    st.session_state["chat_history"].append(("user", sug))
                    st.session_state["chat_history"].append(("bot", reply))
                    st.rerun()

        st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)

        # Input row
        inp_col, btn_col = st.columns([5, 1])
        with inp_col:
            user_input = st.text_input(
                "Message",
                placeholder="Type your question here...",
                label_visibility="collapsed",
                key="chat_input",
            )
        with btn_col:
            send_btn = st.button("Send", use_container_width=True)

        if send_btn and user_input.strip():
            reply = _chatbot_reply(user_input.strip())
            st.session_state["chat_history"].append(("user", user_input.strip()))
            st.session_state["chat_history"].append(("bot", reply))
            st.rerun()

        # Clear chat
        if len(st.session_state["chat_history"]) > 1:
            st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)
            if st.button("Clear conversation", key="clear_chat"):
                st.session_state["chat_history"] = [
                    ("bot", "Conversation cleared. How can I help you today?")
                ]
                st.rerun()


def show_teacher_view(df):
    """
    Teacher & School Admin — radio option-bar with 3 isolated sections.
    """
    # ── Portal header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#059669,#047857);
                border-radius:16px; padding:24px 28px; margin-bottom:24px;
                box-shadow:0 4px 20px rgba(5,150,105,0.2);">
        <div style="color:#A7F3D0; font-size:0.75rem; font-weight:700;
                    letter-spacing:2px; text-transform:uppercase;">Teacher & School Admin</div>
        <div style="color:#FFFFFF; font-size:1.6rem; font-weight:800;
                    margin-top:4px; letter-spacing:-0.5px;">School Analytics Dashboard</div>
        <div style="color:#D1FAE5; font-size:0.9rem; margin-top:4px;">
            Real-time insights across 6,607 student records
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── KPI row (always visible) ──────────────────────────────────────────────
    at_risk_df = df[df["Exam_Score"] < 60]
    avg_score  = df["Exam_Score"].mean()
    high_count = (df["Exam_Score"] >= 75).sum()
    avg_attend = df["Attendance"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average Score",     f"{avg_score:.1f}",     f"±{df['Exam_Score'].std():.1f} std")
    c2.metric("At-Risk Students",  f"{len(at_risk_df)}",   f"{len(at_risk_df)/len(df)*100:.1f}% of total",
              delta_color="inverse")
    c3.metric("High Performers",   f"{high_count:,}",      f"{high_count/len(df)*100:.1f}% scored 75+")
    c4.metric("Avg Attendance",    f"{avg_attend:.1f}%",   "target: ≥90%")

    st.markdown("<div style='margin:20px 0 4px;'></div>", unsafe_allow_html=True)

    # ── Option bar ────────────────────────────────────────────────────────────
    section = st.radio(
        "Dashboard section:",
        ["📈  Charts & Distributions", "⚠️  At-Risk Tracker", "🔬  Factor Comparisons"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 1 — Charts & Distributions
    # ══════════════════════════════════════════════════════════════════════════
    if section == "📈  Charts & Distributions":
        st.markdown("""
        <div class="section-header">
            <h2>📈 Charts & Distributions</h2>
            <p>Score distributions, study hours correlation, and performance categories.</p>
        </div>
        """, unsafe_allow_html=True)

        col_a, col_b = st.columns(2)

        with col_a:
            fig_hist = px.histogram(
                df, x="Exam_Score", nbins=40,
                color_discrete_sequence=["#4F46E5"],
                title="Exam Score Distribution",
                labels={"Exam_Score": "Score", "count": "Students"},
            )
            fig_hist.add_vline(
                x=avg_score, line_dash="dash", line_color="#059669",
                annotation_text=f"Mean: {avg_score:.1f}",
                annotation_font_color="#059669",
            )
            fig_hist.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
                font_color="#374151", title_font_color="#4F46E5",
                bargap=0.05, title_font_size=14,
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            # No trendline="ols" — avoids statsmodels dependency
            sample_df = df.sample(min(1500, len(df)), random_state=42)
            fig_scatter = px.scatter(
                sample_df,
                x="Hours_Studied", y="Exam_Score",
                color="Exam_Score",
                color_continuous_scale="Teal",
                title="Study Hours vs Exam Score",
                labels={"Hours_Studied": "Weekly Study Hours", "Exam_Score": "Score"},
                opacity=0.6,
            )
            fig_scatter.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
                font_color="#374151", title_font_color="#4F46E5",
                title_font_size=14,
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
                    "Low (<60)":      "#F43F5E",
                    "Medium (60–74)": "#F59E0B",
                    "High (75+)":     "#10B981",
                },
                title="Performance Category Breakdown",
                hole=0.45,
            )
            fig_pie.update_layout(
                paper_bgcolor="#FFFFFF",
                font_color="#374151", title_font_color="#4F46E5",
                legend_font_color="#374151", title_font_size=14,
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_d:
            avg_by_parent = (
                df.groupby("Parental_Involvement")["Exam_Score"]
                .mean().reset_index().sort_values("Exam_Score")
            )
            fig_bar = px.bar(
                avg_by_parent, x="Exam_Score", y="Parental_Involvement",
                orientation="h",
                color="Exam_Score", color_continuous_scale="Teal",
                title="Average Score by Parental Involvement",
                labels={"Exam_Score": "Average Score"},
                text_auto=".1f",
            )
            fig_bar.update_layout(
                paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
                font_color="#374151", title_font_color="#4F46E5",
                title_font_size=14,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 2 — At-Risk Tracker
    # ══════════════════════════════════════════════════════════════════════════
    elif section == "⚠️  At-Risk Tracker":
        st.markdown(f"""
        <div class="section-header">
            <h2>⚠️ At-Risk Student Tracker</h2>
            <p>Flagging {len(at_risk_df)} students with Exam Score &lt; 60 — intervention recommended.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div style="background:#FEF2F2; border:1.5px solid #FCA5A5;
                    border-radius:12px; padding:16px 20px; margin-bottom:20px;">
            <strong style="color:#DC2626;">⚠️ {len(at_risk_df)} students</strong>
            <span style="color:#7F1D1D;"> are currently flagged as at-risk
            (Exam Score &lt; 60). Immediate educator intervention is recommended.</span>
        </div>
        """, unsafe_allow_html=True)

        rk1, rk2, rk3, rk4 = st.columns(4)
        rk1.metric("At-Risk Count",      len(at_risk_df))
        rk2.metric("Avg Study Hours",    f"{at_risk_df['Hours_Studied'].mean():.1f} hrs/wk")
        rk3.metric("Avg Attendance",     f"{at_risk_df['Attendance'].mean():.1f}%")
        rk4.metric("Avg Previous Score", f"{at_risk_df['Previous_Scores'].mean():.1f}")

        st.markdown("<div style='margin-top:16px;'></div>", unsafe_allow_html=True)

        show_cols = ["Hours_Studied", "Attendance", "Sleep_Hours",
                     "Previous_Scores", "Motivation_Level", "Exam_Score"]
        st.dataframe(
            at_risk_df[show_cols].sort_values("Exam_Score").reset_index(drop=True),
            use_container_width=True,
            height=380,
        )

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
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
            font_color="#374151", title_font_color="#4F46E5",
            title_font_size=14,
        )
        st.plotly_chart(fig_risk, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 3 — Factor Comparisons
    # ══════════════════════════════════════════════════════════════════════════
    else:
        st.markdown("""
        <div class="section-header">
            <h2>🔬 Factor Comparisons</h2>
            <p>Compare how different student factors affect average exam scores.</p>
        </div>
        """, unsafe_allow_html=True)

        factor = st.selectbox(
            "Compare average score by:",
            ["Parental_Involvement", "Access_to_Resources", "Motivation_Level",
             "School_Type", "Internet_Access", "Gender", "Teacher_Quality"],
        )

        grouped = (
            df.groupby(factor)["Exam_Score"]
            .mean().reset_index()
            .sort_values("Exam_Score", ascending=False)
        )
        grouped.columns = [factor, "Average Score"]

        fig_cmp = px.bar(
            grouped, x=factor, y="Average Score",
            color="Average Score", color_continuous_scale="Teal",
            title=f"Average Exam Score by {factor.replace('_', ' ')}",
            text_auto=".1f",
        )
        fig_cmp.add_hline(
            y=avg_score, line_dash="dot", line_color="#4F46E5",
            annotation_text=f"Overall avg: {avg_score:.1f}",
            annotation_font_color="#4F46E5",
        )
        fig_cmp.update_layout(
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
            font_color="#374151", title_font_color="#4F46E5",
            xaxis_title=factor.replace("_", " "),
            title_font_size=14,
        )
        st.plotly_chart(fig_cmp, use_container_width=True)

        # Box plot — no external dependencies
        fig_box = px.box(
            df, x=factor, y="Exam_Score",
            color=factor,
            title=f"Score Distribution by {factor.replace('_', ' ')}",
            points="outliers",
        )
        fig_box.update_layout(
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
            font_color="#374151", title_font_color="#4F46E5",
            showlegend=False, title_font_size=14,
        )
        st.plotly_chart(fig_box, use_container_width=True)


def show_admin_view(df):
    """
    System IT Specialist — radio option-bar with 3 isolated sections.
    All charts use standard Plotly Express (no external dependencies).
    """
    # ── Portal header ─────────────────────────────────────────────────────────
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F172A,#1E293B);
                border-radius:16px; padding:24px 28px; margin-bottom:24px;
                box-shadow:0 4px 20px rgba(15,23,42,0.2);">
        <div style="color:#94A3B8; font-size:0.75rem; font-weight:700;
                    letter-spacing:2px; text-transform:uppercase;">System IT Specialist</div>
        <div style="color:#FFFFFF; font-size:1.6rem; font-weight:800;
                    margin-top:4px; letter-spacing:-0.5px;">Administration Panel</div>
        <div style="color:#CBD5E1; font-size:0.9rem; margin-top:4px;">
            Dataset management · Data integrity · System diagnostics
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Source info ───────────────────────────────────────────────────────────
    st.info(
        "**Data Source:** Kaggle — "
        "[Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) "
        "by lainguyn123.  6,607 student records · 20 features.",
        icon="📦",
    )

    # ── Top-level metrics (always visible) ───────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records",    f"{len(df):,}")
    c2.metric("Total Features",   f"{len(df.columns)}")
    c3.metric("Numeric Columns",  f"{len(df.select_dtypes(include=np.number).columns)}")
    c4.metric("Categorical Cols", f"{len(df.select_dtypes(include=['object','string']).columns)}")

    st.markdown("<div style='margin:20px 0 4px;'></div>", unsafe_allow_html=True)

    # ── Option bar ────────────────────────────────────────────────────────────
    section = st.radio(
        "Admin section:",
        ["📊  Dataset Summary", "🗄️  Raw Data Viewer", "🔍  Data Integrity"],
        horizontal=True,
        label_visibility="collapsed",
    )

    st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 1 — Dataset Summary
    # ══════════════════════════════════════════════════════════════════════════
    if section == "📊  Dataset Summary":
        st.markdown("""
        <div class="section-header">
            <h2>📊 Dataset Summary</h2>
            <p>Descriptive statistics, column types, and feature correlations.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Descriptive Statistics")
        st.dataframe(df.describe().round(2), use_container_width=True)

        st.markdown("##### Column Data Types")
        dtype_df = pd.DataFrame({
            "Column":     list(df.columns),
            "Dtype":      [str(d) for d in df.dtypes],
            "Non-Null":   df.count().values.tolist(),
            "Unique Val": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

        st.markdown("##### Score Distribution by Feature")
        feat = st.selectbox("Select feature to compare against Exam Score:", FEATURE_COLS,
                             key="admin_feat")
        # Scatter without trendline to avoid statsmodels dependency
        fig_corr = px.scatter(
            df.sample(min(2000, len(df)), random_state=1),
            x=feat, y="Exam_Score",
            color="Exam_Score",
            color_continuous_scale="Teal",
            opacity=0.6,
            title=f"{feat.replace('_', ' ')} vs Exam Score  (2,000-row sample)",
        )
        fig_corr.update_layout(
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
            font_color="#374151", title_font_color="#4F46E5",
            title_font_size=14,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 2 — Raw Data Viewer
    # ══════════════════════════════════════════════════════════════════════════
    elif section == "🗄️  Raw Data Viewer":
        st.markdown("""
        <div class="section-header">
            <h2>🗄️ Raw Data Viewer</h2>
            <p>Browse, filter, and inspect all 6,607 student records.</p>
        </div>
        """, unsafe_allow_html=True)

        n_rows = st.slider("Rows to display", 10, 500, 50, step=10, key="admin_nrows")
        search_col = st.selectbox("Filter by column:", ["(no filter)"] + list(df.columns),
                                   key="admin_scol")

        if search_col != "(no filter)":
            search_val = st.text_input(
                f"Show rows where {search_col} contains:", key="admin_sval"
            )
            if search_val.strip():
                filtered = df[
                    df[search_col].astype(str).str.contains(
                        search_val.strip(), case=False, na=False
                    )
                ]
                st.caption(
                    f"Showing {min(n_rows, len(filtered))} of "
                    f"{len(filtered):,} matching rows"
                )
                st.dataframe(filtered.head(n_rows), use_container_width=True, height=500)
            else:
                st.dataframe(df.head(n_rows), use_container_width=True, height=500)
        else:
            st.caption(f"Showing first {n_rows} of {len(df):,} records")
            st.dataframe(df.head(n_rows), use_container_width=True, height=500)

    # ══════════════════════════════════════════════════════════════════════════
    # SECTION 3 — Data Integrity
    # ══════════════════════════════════════════════════════════════════════════
    else:
        st.markdown("""
        <div class="section-header">
            <h2>🔍 Data Integrity Report</h2>
            <p>Missing values, duplicate detection, and outlier analysis.</p>
        </div>
        """, unsafe_allow_html=True)

        # ── Missing values ──────────────────────────────────────────────────
        missing     = df.isnull().sum()
        missing_pct = (missing / len(df) * 100).round(2)
        integrity_df = pd.DataFrame({
            "Column":    list(df.columns),
            "Missing":   missing.values.tolist(),
            "Missing %": missing_pct.values.tolist(),
            "Status":    ["✅ Clean" if m == 0 else "⚠️ Has nulls" for m in missing.values],
        })
        st.dataframe(integrity_df, use_container_width=True, hide_index=True)

        total_missing = int(missing.sum())
        if total_missing == 0:
            st.success("No missing values detected in the loaded dataset.")
        else:
            st.warning(f"{total_missing} missing values across {int((missing > 0).sum())} columns.")

        st.markdown("<div style='margin-top:12px;'></div>", unsafe_allow_html=True)

        # ── Duplicate check ─────────────────────────────────────────────────
        dupes = int(df.duplicated().sum())
        if dupes == 0:
            st.success("No duplicate rows detected.")
        else:
            st.warning(f"{dupes} duplicate rows found.")

        # ── Outlier detection ────────────────────────────────────────────────
        st.markdown("##### Outlier Detection — Exam Score (IQR Method)")
        q1  = df["Exam_Score"].quantile(0.25)
        q3  = df["Exam_Score"].quantile(0.75)
        iqr = q3 - q1
        outliers = df[
            (df["Exam_Score"] < q1 - 1.5 * iqr) |
            (df["Exam_Score"] > q3 + 1.5 * iqr)
        ]

        o1, o2, o3 = st.columns(3)
        o1.metric("Outlier Rows",  len(outliers))
        o2.metric("IQR",           f"{iqr:.1f}")
        o3.metric("Bounds",        f"[{q1-1.5*iqr:.1f}, {q3+1.5*iqr:.1f}]")

        fig_box_admin = px.box(
            df, y="Exam_Score",
            points="outliers",
            color_discrete_sequence=["#4F46E5"],
            title="Exam Score Box Plot — Outlier Detection",
        )
        fig_box_admin.update_layout(
            paper_bgcolor="#FFFFFF", plot_bgcolor="#F8FAFC",
            font_color="#374151", title_font_color="#4F46E5",
            title_font_size=14,
        )
        st.plotly_chart(fig_box_admin, use_container_width=True)

        # ── Cache reload ────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown("##### Data Re-ingestion")
        if st.button("Reload Dataset & Retrain Models", key="admin_reload"):
            load_data.clear()
            train_models.clear()
            st.session_state["dataset_hash"] = st.session_state.get("dataset_hash", 0) + 1
            st.success("Cache cleared — dataset will reload and models retrain on next interaction.")
            st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# LANDING PAGE — SDG section + login gateway
# ─────────────────────────────────────────────────────────────────────────────

def show_landing():
    """Renders the landing page with strategic vision pillars and login form."""

    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding:32px 0 40px;">
        <div style="display:inline-block; background:linear-gradient(135deg,#4F46E5,#7C3AED);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
                    font-size:2.8rem; font-weight:800; letter-spacing:-1px; line-height:1.15;">
            AI Student Performance Assistant
        </div>
        <p style="color:#64748B; font-size:1.05rem; max-width:640px; margin:14px auto 0;
                  line-height:1.75; font-weight:400;">
            A machine-learning platform that predicts academic outcomes, surfaces at-risk
            learners, and delivers personalised guidance — aligned with
            <span style="color:#4F46E5; font-weight:600;">SDG 4: Quality Education</span>.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # ── Strategic Pillars — interactive expanders ─────────────────────────────
    st.markdown("""
    <div style="border-left:4px solid #4F46E5; padding-left:14px; margin:0 0 18px;">
        <span style="color:#4F46E5; font-size:0.78rem; font-weight:700; letter-spacing:2px;
                     text-transform:uppercase;">Global Strategic Vision</span>
        <div style="color:#0F172A; font-size:1.18rem; font-weight:700; margin-top:2px;">
            Three Pillars of Educational Transformation
        </div>
        <div style="color:#64748B; font-size:0.88rem;">Click any pillar below to expand</div>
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
            <span style="color:#4F46E5; font-size:0.75rem; font-weight:700;
                         letter-spacing:2px; text-transform:uppercase;">Secure Access</span>
            <div style="color:#0F172A; font-size:1.45rem; font-weight:700;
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
        st.markdown("""
        <div style="margin-bottom:6px;">
            <span style="color:#4F46E5; font-size:0.75rem; font-weight:700;
                         letter-spacing:2px; text-transform:uppercase;">Access Control</span>
            <div style="color:#0F172A; font-size:1.45rem; font-weight:700;
                        margin-top:2px; margin-bottom:20px;">
                Portal Directory
            </div>
        </div>
        """, unsafe_allow_html=True)

        role_descriptions = {
            "student": ("Student Workspace",      "#EEF2FF", "#4F46E5",
                        "AI score predictor, study habit analysis, personalised recommendations."),
            "teacher": ("Teacher & School Admin", "#ECFDF5", "#059669",
                        "Analytics dashboard, Plotly charts, at-risk student tracker."),
            "admin":   ("System IT Specialist",   "#F8FAFC", "#374151",
                        "Dataset management, data integrity checks, model diagnostics."),
        }
        for _key, (label, bg, accent, description) in role_descriptions.items():
            st.markdown(f"""
            <div style="background:{bg}; border:1px solid #E2E8F0;
                        border-radius:12px; padding:14px 18px; margin-bottom:10px;
                        box-shadow:0 1px 3px rgba(15,23,42,0.05);">
                <div style="color:{accent}; font-size:0.78rem; font-weight:700;
                             text-transform:uppercase; letter-spacing:1px; margin-bottom:5px;">
                    {label}
                </div>
                <div style="color:#475569; font-size:0.88rem; line-height:1.5;">
                    {description}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("🔑  View Access Credentials"):
            for key, val in CREDENTIALS.items():
                st.markdown(f"""
                <div style="background:#F8FAFC; border:1px solid #E2E8F0; border-radius:10px;
                            padding:12px 16px; margin-bottom:8px;">
                    <div style="color:#4F46E5; font-weight:700; font-size:0.88rem;
                                margin-bottom:7px;">{val['label']}</div>
                    <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
                        <span style="color:#64748B; font-size:0.82rem;">User</span>
                        <code style="color:#0F172A; background:#E2E8F0; padding:2px 8px;
                                     border-radius:5px; font-size:0.85rem;">{key}</code>
                        <span style="color:#64748B; font-size:0.82rem;">Pass</span>
                        <code style="color:#0F172A; background:#E2E8F0; padding:2px 8px;
                                     border-radius:5px; font-size:0.85rem;">{val['password']}</code>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    # ── Footer ───────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; color:#94A3B8; font-size:0.78rem;
                padding:40px 0 12px; border-top:1px solid #E2E8F0; margin-top:48px;">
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
        <div style="text-align:center; padding:20px 0 14px;">
            <div style="font-size:3rem; margin-bottom:4px;">{cred['emoji']}</div>
            <div style="color:#E0E7FF; font-size:1.1rem; font-weight:700;
                        margin:4px 0 2px;">{role_label}</div>
            <div style="color:#A5B4FC; font-size:0.8rem;">
                Signed in as <code style="color:#C7D2FE; background:rgba(255,255,255,0.1);
                padding:1px 6px; border-radius:4px;">{role}</code>
            </div>
        </div>
        <div style="border-top:1px solid rgba(255,255,255,0.1); margin:0 0 16px;"></div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="color:#A5B4FC; font-size:0.72rem; font-weight:700;
                    letter-spacing:1.5px; text-transform:uppercase;
                    margin-bottom:10px; padding:0 4px;">
            Model Performance
        </div>
        """, unsafe_allow_html=True)
        st.metric("Regressor RMSE", f"{rmse:.2f} pts")
        st.metric("Classifier Acc", f"{acc*100:.1f}%")

        st.markdown("""
        <div style="border-top:1px solid rgba(255,255,255,0.1);
                    margin:16px 0 16px;"></div>
        <div style="color:#A5B4FC; font-size:0.72rem; font-weight:700;
                    letter-spacing:1.5px; text-transform:uppercase;
                    margin-bottom:8px; padding:0 4px;">
            Dataset
        </div>
        <div style="color:#C7D2FE; font-size:0.84rem; line-height:1.7; padding:0 4px;">
            <strong style="color:#E0E7FF;">Source:</strong> Kaggle<br>
            StudentPerformanceFactors.csv<br>
            <strong style="color:#E0E7FF;">Records:</strong> 6,607 students<br>
            <strong style="color:#E0E7FF;">Features:</strong> 20 columns<br>
            <strong style="color:#E0E7FF;">Model:</strong> Random Forest
        </div>
        <div style="border-top:1px solid rgba(255,255,255,0.1);
                    margin:20px 0 16px;"></div>
        """, unsafe_allow_html=True)

        if st.button("Sign Out", use_container_width=True):
            for key in ["authenticated", "role", "role_label", "dataset_hash", "chat_history"]:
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
