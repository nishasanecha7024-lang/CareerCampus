
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="CareerCompass",
    page_icon="🎯",
    layout="wide"
)

st.title("🎯 CareerCompass")
st.subheader("AI-Powered Skill Gap & Career Roadmap Analyzer")

st.write(
    "Analyze your current skills, identify skill gaps, "
    "and discover a suitable career learning roadmap."
)


# ----------------------------------
# LOAD CSV DATASET
# ----------------------------------

DATA_PATH = Path(__file__).parent / "data" / "career_skills.csv"

try:
    career_data = pd.read_csv(DATA_PATH)

except FileNotFoundError:
    st.error("career_skills.csv not found inside the data folder.")
    st.stop()


# ----------------------------------
# DATA VALIDATION
# ----------------------------------

required_columns = [
    "career",
    "skill",
    "target_level",
    "importance"
]

if not all(col in career_data.columns for col in required_columns):
    st.error("CSV dataset is missing required columns.")
    st.stop()

if career_data[required_columns].isnull().any().any():
    st.error("CSV dataset contains missing values.")
    st.stop()

if career_data.duplicated(
    subset=["career", "skill"]
).any():
    st.error("Duplicate career and skill combinations found.")
    st.stop()

career_data["target_level"] = pd.to_numeric(
    career_data["target_level"], errors="coerce"
)

career_data["importance"] = pd.to_numeric(
    career_data["importance"], errors="coerce"
)

if career_data[["target_level", "importance"]].isnull().any().any():
    st.error("Target levels and importance must be numeric.")
    st.stop()

if not career_data["target_level"].between(1, 5).all():
    st.error("Target levels must be between 1 and 5.")
    st.stop()

if not career_data["importance"].between(1, 5).all():
    st.error("Importance values must be between 1 and 5.")
    st.stop()


# ----------------------------------
# MACHINE LEARNING MODEL
# ----------------------------------

skill_names = sorted(career_data["skill"].unique())

careers = sorted(career_data["career"].unique())

if len(careers) < 2:
    st.error("Add at least two careers to train the ML model.")
    st.stop()

# Generate demonstration training data.
# These are synthetic profiles, not real student data.

rng = np.random.default_rng(42)

X_samples = []
y_samples = []

for career_name, group in career_data.groupby("career"):

    target_vector = (
        group.set_index("skill")["target_level"]
        .reindex(skill_names)
        .to_numpy(dtype=float)
    )

    for _ in range(200):

        profile = np.clip(
            np.rint(
                target_vector +
                rng.normal(0, 1.1, len(skill_names))
            ),
            1,
            5
        ).astype(int)

        X_samples.append(profile)
        y_samples.append(career_name)


X = np.array(X_samples)
y = np.array(y_samples)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

ml_accuracy = accuracy_score(y_test, y_pred)


# ----------------------------------
# SIDEBAR
# ----------------------------------

st.sidebar.header("👤 Student Profile")

st.sidebar.write(
    "Rate your current skill level."
)

st.sidebar.caption(
    "1 = Beginner | 2 = Basic | 3 = Intermediate | "
    "4 = Advanced | 5 = Expert"
)

selected_career = st.sidebar.selectbox(
    "Select Your Target Career",
    careers
)


# ----------------------------------
# SKILL INPUT
# ----------------------------------

current_skills = {}

st.header("📚 Enter Your Current Skills")

st.write(
    "Adjust the sliders according to your current knowledge."
)

for skill in skill_names:

    current_skills[skill] = st.slider(
        skill,
        min_value=1,
        max_value=5,
        value=2,
        key=f"skill_{skill}"
    )


# ----------------------------------
# ANALYZE BUTTON
# ----------------------------------

if st.button("Analyze My Career", type="primary"):

    # Get selected career requirements

    career_requirements = career_data[
        career_data["career"] == selected_career
    ].copy()

    # Calculate skill gaps

    career_requirements["current_level"] = (
        career_requirements["skill"].map(current_skills)
    )

    career_requirements["skill_gap"] = (
        career_requirements["target_level"] -
        career_requirements["current_level"]
    ).clip(lower=0)

    # Calculate weighted career match

    total_importance = career_requirements["importance"].sum()

    if total_importance == 0:
        st.error("Total skill importance cannot be zero.")
        st.stop()

    career_requirements["weighted_score"] = (
        career_requirements["current_level"] /
        career_requirements["target_level"]
    ).clip(upper=1) * career_requirements["importance"]

    match_percentage = (
        career_requirements["weighted_score"].sum()
        / total_importance
    ) * 100

    # ----------------------------------
    # RESULTS
    # ----------------------------------

    st.header("📊 Your Career Analysis")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Career",
        selected_career
    )

    col2.metric(
        "Career Match",
        f"{match_percentage:.1f}%"
    )

    col3.metric(
        "Skills to Improve",
        int((career_requirements["skill_gap"] > 0).sum())
    )

    # ----------------------------------
    # SKILL GAP CHART
    # ----------------------------------

    st.subheader("📈 Skill Gap Analysis")

    fig = px.bar(
        career_requirements,
        x="skill",
        y=["current_level", "target_level"],
        barmode="group",
        title="Current Skills vs Required Skills",
        labels={
            "value": "Skill Level",
            "skill": "Skills",
            "variable": "Level"
        },
        range_y=[0, 5]
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # ----------------------------------
    # SKILL DETAILS
    # ----------------------------------

    st.subheader("📋 Skill Details")

    display_data = career_requirements[
        [
            "skill",
            "current_level",
            "target_level",
            "skill_gap",
            "importance"
        ]
    ]

    st.dataframe(
        display_data,
        use_container_width=True,
        hide_index=True
    )

    # ----------------------------------
    # LEARNING ROADMAP
    # ----------------------------------

    st.header("🛣️ Your Learning Roadmap")

    gaps = career_requirements[
        career_requirements["skill_gap"] > 0
    ].sort_values(
        by=["importance", "skill_gap"],
        ascending=False
    )

    if gaps.empty:

        st.success(
            "Excellent! You have reached all the target skill levels "
            "for this career in the dataset."
        )

    else:

        for index, (_, row) in enumerate(gaps.iterrows(), start=1):

            st.write(
                f"**Step {index}: Improve {row['skill']}**"
            )

            st.write(
                f"Your level: {row['current_level']} | "
                f"Target level: {row['target_level']}"
            )

            st.progress(
                int(row["current_level"] / 5 * 100)
            )

    # ----------------------------------
    # MACHINE LEARNING RECOMMENDATION
    # ----------------------------------

    st.header("🤖 Machine Learning Career Recommendation")

    student_profile = np.array([
        current_skills[skill]
        for skill in skill_names
    ]).reshape(1, -1)

    predicted_career = model.predict(student_profile)[0]

    probabilities = model.predict_proba(student_profile)[0]

    recommendation_df = pd.DataFrame({
        "Career": model.classes_,
        "Model Score (%)": probabilities * 100
    }).sort_values(
        by="Model Score (%)",
        ascending=False
    )

    st.success(
        f"Recommended career based on your skill profile: "
        f"{predicted_career}"
    )

    st.caption(
        "These scores come from a model trained on synthetic profiles. "
        "They are not probabilities of getting hired or validated "
        "measures of career suitability."
    )

    st.subheader("Compare Career Recommendations")

    st.dataframe(
        recommendation_df.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig_ml = px.bar(
        recommendation_df,
        x="Career",
        y="Model Score (%)",
        title="ML Model Scores by Career",
        range_y=[0, 100]
    )

    st.plotly_chart(
        fig_ml,
        use_container_width=True
    )

    st.caption(
        f"Demonstration test accuracy on synthetic data: "
        f"{ml_accuracy * 100:.1f}%"
    )

    # ----------------------------------
    # DOWNLOAD REPORT
    # ----------------------------------

    st.header("📥 Download Your Report")

    csv_report = career_requirements.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Career Analysis CSV",
        data=csv_report,
        file_name="careercompass_report.csv",
        mime="text/csv"
    )


# ----------------------------------
# DATASET EXPLORER
# ----------------------------------

st.divider()

st.header("🗂️ Career Dataset Explorer")

st.write(
    "Explore the career skills and required levels "
    "stored in your CSV dataset."
)

st.dataframe(
    career_data,
    use_container_width=True,
    hide_index=True
)

st.caption(
    "CareerCompass | Skill Gap & Career Roadmap Analyzer"
)

# ----------------------------------
# O*NET SOFTWARE TECHNOLOGY EXPLORER
# ----------------------------------

st.divider()
st.header("💻 Software Technology Explorer")
st.write(
    "Explore software associated with different occupations using O*NET data."
)

SOFTWARE_PATH = Path(__file__).parent / "data" / "onet_software_careers.csv"

try:
    software_data = pd.read_csv(SOFTWARE_PATH)

    if software_data.empty:
        st.info("The O*NET software dataset is empty.")
    else:
        available_occupations = sorted(
            software_data["career"].dropna().unique().tolist()
        )

        # Map the app's career choices to the available O*NET occupation names.
        # Data Analyst and ML Engineer use related O*NET occupations as proxies.
        career_to_onet = {
            "Data Analyst": "Data Scientists",
            "Data Scientist": "Data Scientists",
            "Software Developer": "Software Developers",
            "ML Engineer": "Software Developers",
            "Database Administrator": "Database Administrators",
            "Computer Systems Analyst": "Computer Systems Analysts",
        }

        default_occupation = career_to_onet.get(
            selected_career, available_occupations[0]
        )
        if default_occupation not in available_occupations:
            default_occupation = available_occupations[0]

        default_index = available_occupations.index(default_occupation)

        selected_occupation = st.selectbox(
            "Select an O*NET Occupation",
            available_occupations,
            index=default_index,
            key=f"onet_occupation_{selected_career}",
        )

        if selected_career in ("Data Analyst", "ML Engineer"):
            st.caption(
                "This is a related O*NET occupation used as a reference; "
                "it is not an exact occupation match."
            )

        # Filter software records for the selected O*NET occupation.
        occupation_software = software_data[
            software_data["career"] == selected_occupation
        ].copy()

        # Count Y values safely, regardless of CSV text casing.
        hot_count = (
            occupation_software["hot_technology"]
            .astype(str).str.strip().str.upper().eq("Y").sum()
        )
        demand_count = (
            occupation_software["in_demand"]
            .astype(str).str.strip().str.upper().eq("Y").sum()
        )

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Software Records", len(occupation_software))
        col2.metric("Hot Technology", int(hot_count))
        col3.metric("In Demand", int(demand_count))

        st.subheader("Available Software")
        st.dataframe(
            occupation_software,
            use_container_width=True,
            hide_index=True,
        )

        hot_software = occupation_software[
            occupation_software["hot_technology"]
            .astype(str).str.strip().str.upper().eq("Y")
        ]

        st.subheader("🔥 Hot Technologies")
        if not hot_software.empty:
            st.dataframe(
                hot_software[["software", "software_category"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No hot technology records found for this occupation.")

except FileNotFoundError:
    st.warning(
        "O*NET software dataset was not found. "
        "Please check that data/onet_software_careers.csv exists."
    )
except KeyError as error:
    st.error(
        f"The O*NET software CSV is missing the expected column: {error}. "
        "Please rerun prepare_onet.py."
    )
