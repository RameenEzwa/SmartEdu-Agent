# =============================================================================
# AI Student Performance Assistant
# Supports SDG 4: Quality Education
# =============================================================================
# This program loads a student dataset, analyzes it, and uses machine learning
# to help educators and students understand performance patterns.
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend (works in Replit)
import matplotlib.pyplot as plt
import os
import sys

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, accuracy_score
from sklearn.preprocessing import LabelEncoder

# ─────────────────────────────────────────────
# GLOBAL VARIABLES
# ─────────────────────────────────────────────
DATASET_FILE = "StudentPerformanceFactors.csv"
CHARTS_DIR = "charts"
df = None                    # Will hold the loaded dataset
regression_model = None      # Linear regression for score prediction
classifier_model = None      # Random forest for category prediction
le_dict = {}                 # Label encoders for categorical columns


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_dataset():
    """
    Loads the CSV dataset into a global DataFrame.
    Handles missing values and prepares the data.
    """
    global df
    if not os.path.exists(DATASET_FILE):
        print(f"\n[ERROR] Dataset '{DATASET_FILE}' not found.")
        print("Please make sure the CSV file is in the same folder as app.py.")
        sys.exit(1)

    df = pd.read_csv(DATASET_FILE)

    # Drop rows where the target column (Exam_Score) is missing
    df.dropna(subset=["Exam_Score"], inplace=True)

    # Fill missing numeric values with the column median (pandas 3.x compatible)
    for col in df.select_dtypes(include=[np.number]).columns:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categorical/string values with the column mode
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].fillna(df[col].mode()[0])

    print(f"\n[OK] Dataset loaded successfully! ({len(df)} student records found)")


# ─────────────────────────────────────────────
# 2. MACHINE LEARNING — MODEL TRAINING
# ─────────────────────────────────────────────

def encode_features():
    """
    Encodes categorical columns into numeric values so scikit-learn can use them.
    Returns a fully numeric copy of the DataFrame.
    """
    global le_dict
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=["object", "string"]).columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        le_dict[col] = le  # Save encoder for later use
    return df_encoded


def train_models():
    """
    Trains two models:
      1. Linear Regression  → predicts numeric Exam_Score
      2. Random Forest      → classifies performance as Low / Medium / High
    """
    global regression_model, classifier_model

    df_encoded = encode_features()

    # ── Features and target ──────────────────────────────────────────────────
    feature_cols = ["Hours_Studied", "Attendance", "Sleep_Hours",
                    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"]
    X = df_encoded[feature_cols]
    y_score = df_encoded["Exam_Score"]

    # Create performance categories: Low (<60), Medium (60-74), High (75+)
    # include_lowest=True ensures the minimum score value is included
    y_category = pd.cut(
        y_score,
        bins=[0, 59, 74, 200],           # 200 as upper cap handles any outliers
        labels=["Low", "Medium", "High"],
        include_lowest=True
    )

    # Drop rows where category could not be assigned (rare edge cases)
    valid_mask = y_category.notna()
    X_clean = X[valid_mask]
    y_score_clean = y_score[valid_mask]
    y_category_clean = y_category[valid_mask]

    # ── Train-test split ─────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_clean, y_score_clean, test_size=0.2, random_state=42
    )
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clean, y_category_clean, test_size=0.2, random_state=42
    )

    # ── Regression model ─────────────────────────────────────────────────────
    regression_model = LinearRegression()
    regression_model.fit(X_train, y_train)
    y_pred = regression_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # ── Classifier model ─────────────────────────────────────────────────────
    classifier_model = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier_model.fit(X_train_c, y_train_c)
    y_pred_c = classifier_model.predict(X_test_c)
    acc = accuracy_score(y_test_c, y_pred_c)

    print(f"\n[OK] Models trained!")
    print(f"     Regression  RMSE  : {rmse:.2f} points")
    print(f"     Classifier Accuracy: {acc * 100:.1f}%")


# ─────────────────────────────────────────────
# 3. MENU FEATURE FUNCTIONS
# ─────────────────────────────────────────────

def view_dataset_summary():
    """Feature 1 — Prints a statistical summary of the dataset."""
    print("\n" + "=" * 60)
    print("  DATASET SUMMARY")
    print("=" * 60)
    print(f"  Total students  : {len(df)}")
    print(f"  Total features  : {len(df.columns)}")
    print(f"  Columns         : {', '.join(df.columns.tolist())}")
    print()
    print("── Numeric Column Statistics ──────────────────────────────")
    print(df.describe().round(2).to_string())
    print()

    # Show counts of categorical columns
    cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if cat_cols:
        print("── Categorical Columns ─────────────────────────────────────")
        for col in cat_cols[:5]:  # Show first 5 to keep it readable
            top = df[col].value_counts().head(3)
            print(f"  {col}: {dict(top)}")
    print()


def show_average_scores():
    """Feature 2 — Shows average exam scores broken down by key factors."""
    print("\n" + "=" * 60)
    print("  AVERAGE EXAM SCORES BY KEY FACTORS")
    print("=" * 60)

    overall_avg = df["Exam_Score"].mean()
    print(f"\n  Overall Average Exam Score: {overall_avg:.2f}\n")

    groups = {
        "Parental Involvement": "Parental_Involvement",
        "Access to Resources": "Access_to_Resources",
        "Motivation Level": "Motivation_Level",
        "School Type": "School_Type",
        "Internet Access": "Internet_Access",
    }

    for label, col in groups.items():
        if col in df.columns:
            avg = df.groupby(col)["Exam_Score"].mean().round(2)
            print(f"  By {label}:")
            for category, score in avg.items():
                print(f"    {category:<20} → {score} avg score")
            print()


def detect_weak_students():
    """Feature 3 — Lists students who are at risk (score below 60)."""
    print("\n" + "=" * 60)
    print("  WEAK-PERFORMING STUDENTS (Score < 60)")
    print("=" * 60)

    weak = df[df["Exam_Score"] < 60].copy()

    if weak.empty:
        print("\n  No students scored below 60 in this dataset.")
    else:
        print(f"\n  Found {len(weak)} at-risk students ({len(weak)/len(df)*100:.1f}% of dataset)\n")
        cols_to_show = ["Hours_Studied", "Attendance", "Previous_Scores",
                        "Exam_Score", "Motivation_Level"]
        cols_available = [c for c in cols_to_show if c in weak.columns]
        print(weak[cols_available].head(20).to_string(index=False))
        print(f"\n  Avg study hours (weak students) : {weak['Hours_Studied'].mean():.1f} hrs/wk")
        print(f"  Avg attendance  (weak students) : {weak['Attendance'].mean():.1f}%")
    print()


def predict_from_hours():
    """Feature 4 — Predicts exam score based on study hours entered by user."""
    print("\n" + "=" * 60)
    print("  PREDICT PERFORMANCE FROM STUDY HOURS")
    print("=" * 60)

    if regression_model is None:
        print("\n  [ERROR] Models not trained yet. Please restart the app.")
        return

    try:
        hours = float(input("\n  Enter weekly study hours (e.g. 20): "))
        if hours < 0 or hours > 168:
            print("  [ERROR] Please enter a realistic number of hours (0–168).")
            return

        # Use average values for other features, vary only Hours_Studied
        avg = df[["Attendance", "Sleep_Hours", "Previous_Scores",
                  "Tutoring_Sessions", "Physical_Activity"]].median()

        sample = np.array([[hours,
                            avg["Attendance"],
                            avg["Sleep_Hours"],
                            avg["Previous_Scores"],
                            avg["Tutoring_Sessions"],
                            avg["Physical_Activity"]]])

        predicted_score = regression_model.predict(sample)[0]
        predicted_score = max(0, min(100, predicted_score))  # Clamp to 0-100

        # Determine category
        if predicted_score < 60:
            category = "Low"
            emoji = "⚠"
        elif predicted_score < 75:
            category = "Medium"
            emoji = "~"
        else:
            category = "High"
            emoji = "★"

        print(f"\n  Study Hours Per Week : {hours:.0f} hrs")
        print(f"  Predicted Exam Score : {predicted_score:.1f} / 100")
        print(f"  Performance Category : {emoji} {category}")

        # Compare to dataset average
        avg_score = df["Exam_Score"].mean()
        diff = predicted_score - avg_score
        if diff >= 0:
            print(f"  vs. Dataset Average  : +{diff:.1f} above average ({avg_score:.1f})")
        else:
            print(f"  vs. Dataset Average  : {diff:.1f} below average ({avg_score:.1f})")

    except ValueError:
        print("\n  [ERROR] Please enter a valid number.")
    print()


def give_recommendations():
    """Feature 5 — Asks for student details and gives personalised advice."""
    print("\n" + "=" * 60)
    print("  STUDY RECOMMENDATIONS")
    print("=" * 60)
    print("  Answer a few quick questions for personalised advice.\n")

    try:
        hours = float(input("  Weekly study hours  : "))
        attendance = float(input("  Attendance %        : "))
        sleep = float(input("  Sleep hours/night   : "))
        prev_score = float(input("  Previous exam score : "))
    except ValueError:
        print("\n  [ERROR] Please enter valid numbers only.")
        return

    print("\n  ── Recommendations ─────────────────────────────────────")

    # Study hours advice
    avg_hours = df["Hours_Studied"].mean()
    if hours < avg_hours * 0.6:
        print(f"  [Study Time]   You study {hours:.0f} hrs/wk — well below average ({avg_hours:.0f} hrs).")
        print("                 Aim to add at least 5 more hours per week.")
    elif hours >= avg_hours * 1.2:
        print(f"  [Study Time]   Great! You study {hours:.0f} hrs/wk — above average. Keep it up!")
    else:
        print(f"  [Study Time]   You study {hours:.0f} hrs/wk — about average. Try to increase slightly.")

    # Attendance advice
    if attendance < 75:
        print(f"  [Attendance]   {attendance:.0f}% attendance is low. Try to attend at least 80% of classes.")
    elif attendance >= 90:
        print(f"  [Attendance]   {attendance:.0f}% attendance — excellent commitment!")
    else:
        print(f"  [Attendance]   {attendance:.0f}% attendance is acceptable. Aim for 90%+ for best results.")

    # Sleep advice
    if sleep < 6:
        print("  [Sleep]        Less than 6 hours impairs memory. Aim for 7-9 hours.")
    elif sleep > 9:
        print("  [Sleep]        Oversleeping can reduce focus. 7-9 hours is optimal.")
    else:
        print(f"  [Sleep]        {sleep:.0f} hrs/night — great sleep schedule!")

    # Previous score advice
    if prev_score < 60:
        print(f"  [Past Scores]  Score of {prev_score:.0f} suggests foundational gaps.")
        print("                 Consider tutoring sessions and reviewing core concepts.")
    elif prev_score >= 80:
        print(f"  [Past Scores]  Score of {prev_score:.0f} is strong. Maintain consistency!")
    else:
        print(f"  [Past Scores]  Score of {prev_score:.0f} — on track. Focus on weak topics.")

    # General tips
    print("\n  ── General Tips ────────────────────────────────────────")
    print("  • Use active recall instead of passive re-reading")
    print("  • Break study sessions into 25-min blocks (Pomodoro technique)")
    print("  • Review notes within 24 hours of each class")
    print("  • Seek tutoring early — don't wait until exams")
    print()


def show_charts():
    """Feature 6 — Generates and saves multiple charts to the charts/ folder."""
    os.makedirs(CHARTS_DIR, exist_ok=True)

    print("\n" + "=" * 60)
    print("  GENERATING CHARTS  →  saved to 'charts/' folder")
    print("=" * 60)

    saved = []

    # ── Chart 1: Exam Score Distribution ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(df["Exam_Score"], bins=30, color="#4C72B0", edgecolor="white", linewidth=0.5)
    ax.set_title("Exam Score Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Exam Score")
    ax.set_ylabel("Number of Students")
    ax.axvline(df["Exam_Score"].mean(), color="red", linestyle="--",
               label=f"Mean: {df['Exam_Score'].mean():.1f}")
    ax.legend()
    plt.tight_layout()
    path1 = os.path.join(CHARTS_DIR, "1_score_distribution.png")
    fig.savefig(path1, dpi=120)
    plt.close(fig)
    saved.append(path1)
    print(f"  [1] Score Distribution       → {path1}")

    # ── Chart 2: Study Hours vs Exam Score (scatter) ──────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["Hours_Studied"], df["Exam_Score"], alpha=0.3,
               color="#55A868", edgecolors="none", s=20)
    # Add regression trend line
    m, b = np.polyfit(df["Hours_Studied"], df["Exam_Score"], 1)
    x_line = np.linspace(df["Hours_Studied"].min(), df["Hours_Studied"].max(), 100)
    ax.plot(x_line, m * x_line + b, color="red", linewidth=2, label="Trend line")
    ax.set_title("Study Hours vs Exam Score", fontsize=14, fontweight="bold")
    ax.set_xlabel("Weekly Study Hours")
    ax.set_ylabel("Exam Score")
    ax.legend()
    plt.tight_layout()
    path2 = os.path.join(CHARTS_DIR, "2_hours_vs_score.png")
    fig.savefig(path2, dpi=120)
    plt.close(fig)
    saved.append(path2)
    print(f"  [2] Hours vs Score           → {path2}")

    # ── Chart 3: Average Score by Parental Involvement ─────────────────────────
    if "Parental_Involvement" in df.columns:
        fig, ax = plt.subplots(figsize=(8, 5))
        avg_by_parent = df.groupby("Parental_Involvement")["Exam_Score"].mean().sort_values()
        colors = ["#C44E52", "#DD8452", "#4C72B0"]
        avg_by_parent.plot(kind="barh", ax=ax, color=colors[:len(avg_by_parent)])
        ax.set_title("Average Score by Parental Involvement", fontsize=14, fontweight="bold")
        ax.set_xlabel("Average Exam Score")
        for i, v in enumerate(avg_by_parent):
            ax.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=10)
        plt.tight_layout()
        path3 = os.path.join(CHARTS_DIR, "3_parental_involvement.png")
        fig.savefig(path3, dpi=120)
        plt.close(fig)
        saved.append(path3)
        print(f"  [3] Parental Involvement     → {path3}")

    # ── Chart 4: Attendance vs Exam Score ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(df["Attendance"], df["Exam_Score"], alpha=0.3,
               color="#C44E52", edgecolors="none", s=20)
    m2, b2 = np.polyfit(df["Attendance"], df["Exam_Score"], 1)
    x2 = np.linspace(df["Attendance"].min(), df["Attendance"].max(), 100)
    ax.plot(x2, m2 * x2 + b2, color="navy", linewidth=2, label="Trend line")
    ax.set_title("Attendance vs Exam Score", fontsize=14, fontweight="bold")
    ax.set_xlabel("Attendance (%)")
    ax.set_ylabel("Exam Score")
    ax.legend()
    plt.tight_layout()
    path4 = os.path.join(CHARTS_DIR, "4_attendance_vs_score.png")
    fig.savefig(path4, dpi=120)
    plt.close(fig)
    saved.append(path4)
    print(f"  [4] Attendance vs Score      → {path4}")

    # ── Chart 5: Performance Category Pie Chart ───────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 7))
    categories = pd.cut(
        df["Exam_Score"],
        bins=[0, 59, 74, 200],
        labels=["Low (<60)", "Medium (60-74)", "High (75+)"],
        include_lowest=True
    ).value_counts()
    ax.pie(
        categories,
        labels=categories.index,
        autopct="%1.1f%%",
        colors=["#C44E52", "#DD8452", "#55A868"],
        startangle=140,
        wedgeprops=dict(edgecolor="white", linewidth=1.5)
    )
    ax.set_title("Student Performance Distribution", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path5 = os.path.join(CHARTS_DIR, "5_performance_pie.png")
    fig.savefig(path5, dpi=120)
    plt.close(fig)
    saved.append(path5)
    print(f"  [5] Performance Pie Chart    → {path5}")

    # ── Chart 6: Feature Importance (Random Forest) ───────────────────────────
    if classifier_model is not None:
        feature_cols = ["Hours_Studied", "Attendance", "Sleep_Hours",
                        "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"]
        importances = classifier_model.feature_importances_
        sorted_idx = np.argsort(importances)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.barh([feature_cols[i] for i in sorted_idx],
                importances[sorted_idx], color="#4C72B0")
        ax.set_title("Feature Importance for Performance Prediction",
                     fontsize=14, fontweight="bold")
        ax.set_xlabel("Importance Score")
        plt.tight_layout()
        path6 = os.path.join(CHARTS_DIR, "6_feature_importance.png")
        fig.savefig(path6, dpi=120)
        plt.close(fig)
        saved.append(path6)
        print(f"  [6] Feature Importance       → {path6}")

    print(f"\n  Done! {len(saved)} charts saved to the '{CHARTS_DIR}/' folder.")
    print("  Open the folder in the Replit file tree to view them.")
    print()


def predict_performance():
    """Feature 7 — Predicts full performance category from detailed inputs."""
    print("\n" + "=" * 60)
    print("  FULL PERFORMANCE PREDICTION (Machine Learning)")
    print("=" * 60)
    print("  Enter student details for a complete AI prediction.\n")

    if classifier_model is None or regression_model is None:
        print("  [ERROR] Models not trained. Please restart the app.")
        return

    try:
        hours = float(input("  Weekly study hours      : "))
        attendance = float(input("  Attendance (%)          : "))
        sleep = float(input("  Sleep hours per night   : "))
        prev_score = float(input("  Previous exam score     : "))
        tutoring = float(input("  Tutoring sessions/month : "))
        activity = float(input("  Physical activity hrs/wk: "))
    except ValueError:
        print("\n  [ERROR] Please enter valid numbers only.")
        return

    sample = np.array([[hours, attendance, sleep, prev_score, tutoring, activity]])

    # Regression prediction
    predicted_score = regression_model.predict(sample)[0]
    predicted_score = max(0, min(100, predicted_score))

    # Classifier prediction
    predicted_category = classifier_model.predict(sample)[0]

    print("\n  ── AI Prediction Results ───────────────────────────────")
    print(f"  Predicted Exam Score    : {predicted_score:.1f} / 100")
    print(f"  Performance Category    : {predicted_category}")

    if predicted_category == "High":
        print("  Outlook                 : Excellent — keep up the great work!")
    elif predicted_category == "Medium":
        print("  Outlook                 : Good — a little more effort can push you higher!")
    else:
        print("  Outlook                 : At risk — please seek help and increase study time.")

    print()


# ─────────────────────────────────────────────
# 4. MAIN MENU
# ─────────────────────────────────────────────

def print_banner():
    """Prints the welcome banner."""
    print("\n" + "=" * 60)
    print("       AI STUDENT PERFORMANCE ASSISTANT")
    print("       Powered by Machine Learning | SDG 4: Quality Education")
    print("=" * 60)


def print_menu():
    """Prints the main menu options."""
    print("\n  Choose an option:")
    print("  ─────────────────────────────────────────────────────────")
    print("  [1]  View dataset summary")
    print("  [2]  Show average student scores")
    print("  [3]  Detect weak-performing students")
    print("  [4]  Predict score from study hours")
    print("  [5]  Get personalised study recommendations")
    print("  [6]  Show graphs and charts")
    print("  [7]  Full AI performance prediction")
    print("  [0]  Exit")
    print("  ─────────────────────────────────────────────────────────")


def main():
    """Main entry point — loads data, trains models, runs the menu loop."""

    # ── Startup ───────────────────────────────────────────────────────────────
    print_banner()
    print("\n  Starting up...")
    load_dataset()
    train_models()

    # ── Menu loop ─────────────────────────────────────────────────────────────
    while True:
        print_menu()

        choice = input("  Enter your choice (0-7): ").strip()

        if choice == "1":
            view_dataset_summary()
        elif choice == "2":
            show_average_scores()
        elif choice == "3":
            detect_weak_students()
        elif choice == "4":
            predict_from_hours()
        elif choice == "5":
            give_recommendations()
        elif choice == "6":
            show_charts()
        elif choice == "7":
            predict_performance()
        elif choice == "0":
            print("\n  Thank you for using the AI Student Performance Assistant!")
            print("  Remember: education is the most powerful tool to change the world.")
            print("  — SDG 4: Quality Education\n")
            break
        else:
            print("\n  [!] Invalid choice. Please enter a number from 0 to 7.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    main()
