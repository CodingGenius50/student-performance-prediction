
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- DESIGN ----------------
st.markdown("""
<style>
.stApp {background:#f3f6fb;color:#172b4d;}
.block-container {padding-top:1.5rem;max-width:1250px;}
section[data-testid="stSidebar"] {
    background:#102f59;
}
section[data-testid="stSidebar"] * {
    color:white !important;
}
.hero {
    background:linear-gradient(120deg,#102f59,#1766ad);
    padding:30px;border-radius:17px;color:white;
    margin-bottom:22px;
}
.hero h1 {color:white;font-size:30px;}
.hero p {color:#e1edff;}
.section {
    font-size:24px;font-weight:750;color:#123b70;
    margin:12px 0;
}
.small {color:#64748b;font-size:14px;}
div[data-testid="stMetric"] {
    background:white;padding:17px;border-radius:12px;
    border:1px solid #e2eaf4;
}
div[data-testid="stMetricValue"] {color:#1559a6;}
.stButton>button {
    background:#1559a6;color:white;border-radius:8px;
    border:0;font-weight:650;
}
.footer {
    text-align:center;color:#718096;
    padding:25px;font-size:13px;
}
</style>
""", unsafe_allow_html=True)


# ---------------- MODEL ----------------
FEATURES = [
    "studytime", "absences", "failures", "freetime",
    "age", "famsup", "paid", "health"
]

@st.cache_resource
def load_model():
    with open("student_performance_model.pkl", "rb") as f:
        return pickle.load(f)

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ---------------- DATASET ----------------
@st.cache_data
def read_dataset(file_bytes):
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes), sep=";")

with st.sidebar:
    st.markdown("## 🎓 Student AI")
    st.caption("Academic Performance System")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Dataset Explorer",
            "EDA Analysis",
            "Model Comparison",
            "Feature Analysis",
            "Live Prediction",
            "About Project"
        ]
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("UCI Student Performance Dataset")


# ---------------- HEADER ----------------
def header(title, description):
    st.markdown(f"""
    <div class="hero">
        <h1>{title}</h1>
        <p>{description}</p>
    </div>
    """, unsafe_allow_html=True)


def section(title):
    st.markdown(f'<div class="section">{title}</div>',
                unsafe_allow_html=True)


# ---------------- DATA UPLOAD ----------------
st.sidebar.markdown("### 📂 Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload student-mat.csv",
    type=["csv"]
)

df = None

try:
    if uploaded_file is not None:
        df = read_dataset(uploaded_file.getvalue())
    elif os.path.exists("student-mat.csv"):
        df = pd.read_csv("student-mat.csv", sep=";")
except Exception as e:
    st.sidebar.error(f"Dataset error: {e}")


# ---------------- DASHBOARD ----------------
if page == "Dashboard":

    header(
        "🎓 Student Performance Prediction",
        "Machine Learning Based Academic Performance Analysis System"
    )

    section("Project Overview")

    st.write(
        "This project predicts students' final academic grades "
        "using study habits, personal information and family-related factors."
    )

    a, b, c, d = st.columns(4)

    a.metric("Total Students", "395")
    b.metric("Dataset Features", "33")
    c.metric("Selected Features", "8")
    d.metric("Prediction Scale", "0 – 20")

    section("Machine Learning Model")

    x, y = st.columns(2)

    with x:
        st.markdown("### 🌳 Random Forest Regressor")
        st.write(
            "The final prediction model uses an ensemble of "
            "decision trees to estimate students' final grades."
        )
        st.metric("Number of Trees", "100")

    with y:
        st.markdown("### 📊 Model Evaluation")
        st.write("Evaluation was performed using a train-test split.")
        st.metric("Training Samples", "316")
        st.metric("Testing Samples", "79")

    section("Project Workflow")

    st.markdown("""
    1. Dataset Collection
    2. Data Understanding and Exploration
    3. Feature Selection
    4. Train-Test Split
    5. Model Training
    6. Model Evaluation
    7. Student Performance Prediction
    """)

    st.info("Navigate through the sidebar to explore all project sections.")


# ---------------- DATASET EXPLORER ----------------
elif page == "Dataset Explorer":

    header("📂 Dataset Explorer", "Explore and understand the student dataset")

    if df is None:
        st.warning("Please upload student-mat.csv from the sidebar.")
    else:
        a, b, c = st.columns(3)
        a.metric("Total Rows", len(df))
        b.metric("Total Columns", len(df.columns))
        c.metric("Missing Values", int(df.isnull().sum().sum()))

        section("Dataset Preview")

        st.dataframe(df.head(20), use_container_width=True)

        section("Dataset Information")

        st.write("Column Names")
        st.write(list(df.columns))

        st.write("Statistical Summary")
        st.dataframe(df.describe(include="all"), use_container_width=True)

        section("Search Dataset")

        selected_column = st.selectbox(
            "Select a column",
            df.columns
        )

        search_value = st.text_input("Search value")

        if search_value:
            filtered = df[
                df[selected_column].astype(str).str.contains(
                    search_value, case=False, na=False
                )
            ]
            st.dataframe(filtered, use_container_width=True)
        else:
            st.caption("Enter a value to filter the dataset.")

        st.download_button(
            "⬇ Download Dataset",
            df.to_csv(index=False).encode("utf-8"),
            "student_dataset.csv",
            "text/csv"
        )


# ---------------- EDA ----------------
elif page == "EDA Analysis":

    header("📊 Exploratory Data Analysis", "Understand patterns in student data")

    if df is None:
        st.warning("Upload student-mat.csv from the sidebar to view EDA.")
    elif "G3" not in df.columns:
        st.error("Target column G3 was not found.")
    else:
        section("Target Variable: Final Grade (G3)")

        a, b, c = st.columns(3)
        a.metric("Average Grade", f"{df['G3'].mean():.2f}")
        b.metric("Highest Grade", f"{df['G3'].max():.0f}")
        c.metric("Lowest Grade", f"{df['G3'].min():.0f}")

        section("Final Grade Distribution")

        grade_counts = (
            df["G3"].value_counts().sort_index()
        )
        st.bar_chart(grade_counts)

        section("Feature Distribution")

        numeric_columns = df.select_dtypes(include=np.number).columns.tolist()

        selected = st.selectbox(
            "Select a numerical feature",
            numeric_columns
        )

        st.bar_chart(df[selected].value_counts().sort_index())

        section("Correlation Analysis")

        correlation = df.select_dtypes(include=np.number).corr()

        st.dataframe(
            correlation.round(2),
            use_container_width=True
        )

        if "G3" in correlation.columns:
            st.write("Correlation with Final Grade (G3)")
            st.bar_chart(
                correlation["G3"].drop("G3").sort_values()
            )


# ---------------- MODEL COMPARISON ----------------
elif page == "Model Comparison":

    header("⚖️ Model Comparison", "Compare three regression algorithms")

    section("Evaluation Metrics")

    metrics = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Decision Tree",
            "Random Forest"
        ],
        "MAE": [3.740, 3.848, 3.698],
        "RMSE": [4.573, 5.062, 4.627],
        "R2 Score": [-0.020, -0.249, -0.044]
    })

    st.dataframe(
        metrics.style.format({
            "MAE": "{:.3f}",
            "RMSE": "{:.3f}",
            "R2 Score": "{:.3f}"
        }),
        use_container_width=True
    )

    section("MAE Comparison")
    st.bar_chart(metrics.set_index("Model")[["MAE"]])

    section("RMSE Comparison")
    st.bar_chart(metrics.set_index("Model")[["RMSE"]])

    section("R² Score Comparison")
    st.bar_chart(metrics.set_index("Model")[["R2 Score"]])

    st.info(
        "Lower MAE and RMSE indicate lower prediction errors. "
        "Higher R² indicates a better fit."
    )

    st.warning(
        "The reported test scores are low, including negative R² values. "
        "The models have limited predictive performance on this test split."
    )


# ---------------- FEATURE ANALYSIS ----------------
elif page == "Feature Analysis":

    header("🔍 Feature Analysis", "Understand the selected prediction features")

    section("Selected Input Features")

    descriptions = {
        "studytime": "Weekly study time",
        "absences": "Number of school absences",
        "failures": "Number of past class failures",
        "freetime": "Free time after school",
        "age": "Student age",
        "famsup": "Family educational support",
        "paid": "Extra paid classes",
        "health": "Current health status"
    }

    feature_table = pd.DataFrame({
        "Feature": FEATURES,
        "Description": [descriptions[x] for x in FEATURES]
    })

    st.dataframe(feature_table, use_container_width=True)

    section("Random Forest Feature Importance")

    if hasattr(model, "feature_importances_"):
        importance = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        st.bar_chart(
            importance.set_index("Feature")
        )

        st.dataframe(
            importance,
            use_container_width=True
        )
    else:
        st.info("Feature importance is not available for this model.")

    st.caption(
        "Feature importance indicates the model's relative use of "
        "features, not causation."
    )


# ---------------- LIVE PREDICTION ----------------
elif page == "Live Prediction":

    header("🧠 Live Student Prediction", "Predict an estimated final academic grade")

    section("Enter Student Information")

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:
            st.markdown("#### 📚 Study Habits")

            studytime = st.selectbox(
                "Weekly Study Time",
                [1, 2, 3, 4],
                format_func=lambda x: {
                    1: "Less than 2 hours",
                    2: "2–5 hours",
                    3: "5–10 hours",
                    4: "More than 10 hours"
                }[x]
            )

            absences = st.number_input(
                "Number of Absences",
                0, 100, 4
            )

            failures = st.selectbox(
                "Past Class Failures",
                [0, 1, 2, 3]
            )

            freetime = st.select_slider(
                "Free Time After School",
                [1, 2, 3, 4, 5],
                value=3
            )

        with right:
            st.markdown("#### 👨‍🎓 Personal Factors")

            age = st.slider("Student Age", 15, 22, 16)

            famsup = st.selectbox(
                "Family Educational Support",
                ["Yes", "No"]
            )

            paid = st.selectbox(
                "Extra Paid Classes",
                ["Yes", "No"]
            )

            health = st.select_slider(
                "Current Health Status",
                [1, 2, 3, 4, 5],
                value=4
            )

        submitted = st.form_submit_button(
            "🔍 Predict Student Performance",
            use_container_width=True
        )

    if submitted:

        input_data = pd.DataFrame([{
            "studytime": studytime,
            "absences": absences,
            "failures": failures,
            "freetime": freetime,
            "age": age,
            "famsup": 1 if famsup == "Yes" else 0,
            "paid": 1 if paid == "Yes" else 0,
            "health": health
        }], columns=FEATURES)

        try:
            result = float(model.predict(input_data)[0])
            result = max(0, min(20, result))

            st.session_state["prediction_result"] = result

        except Exception as e:
            st.error(f"Prediction Error: {e}")

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        section("Prediction Result")

        st.metric("Estimated Final Grade", f"{result:.2f} / 20")

        st.progress(result / 20)

        if result >= 14:
            st.success("Good predicted academic performance.")
        elif result >= 10:
            st.info("Moderate predicted academic performance.")
        else:
            st.warning("Low predicted academic performance.")

        st.caption(
            "This is an estimated prediction, not a guaranteed exam result."
        )


# ---------------- ABOUT ----------------
elif page == "About Project":

    header("ℹ️ About Project", "Project background, objectives and methodology")

    section("Project Title")

    st.markdown("""
    **Student Study Habit and Academic Performance Prediction**
    """)

    section("Project Objective")

    st.write(
        "The main objective is to develop a machine learning system "
        "that estimates students' final academic grades using study "
        "habits, personal factors and family support."
    )

    section("Dataset")

    st.write("""
    - Dataset: UCI Student Performance Dataset
    - Students: 395
    - Original features: 33
    - Target variable: G3 (Final Grade)
    - Selected input features: 8
    """)

    section("Selected Features")
    st.write(", ".join(FEATURES))

    section("Methodology")

    st.markdown("""
    1. Data Collection
    2. Data Preprocessing
    3. Feature Selection
    4. Train-Test Split (80:20)
    5. Model Training
    6. Model Evaluation
    7. Final Prediction
    """)

    section("Technologies Used")

    st.write("""
    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit
    - Random Forest Regression
    """)

    section("Limitations")

    st.write(
        "The model provides an estimated grade based on selected "
        "features. Its test performance is limited, so predictions "
        "should not be treated as guaranteed academic outcomes."
    )


# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
<hr>
<b>Student Study Habit and Academic Performance Prediction</b>
<br>
Python | Pandas | NumPy | Scikit-learn | Streamlit
<br>
Academic Machine Learning Project
</div>
""", unsafe_allow_html=True)
