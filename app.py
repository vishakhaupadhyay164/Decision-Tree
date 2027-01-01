
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="TreeSense | Decision Tree AI",
    page_icon="🌳",
    layout="wide"
)

APP_NAME = "TreeSense"
MODEL_PATH = Path(__file__).with_name("decision_tree_model.pkl")

# Optional encoded category dropdowns
FEATURE_OPTIONS = {}

# Example:
# FEATURE_OPTIONS = {
#     "gender": {"Male": 1, "Female": 0}
# }

CLASS_LABELS = {}

# ================= CUSTOM CSS =================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background-color: #0b1020;
    color: #ffffff;
}

.block-container {
    max-width: 1200px;
    padding-top: 2rem;
}

.hero {
    padding: 35px;
    border-radius: 20px;
    background: linear-gradient(120deg,#202c50,#174b53);
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
    color: #ffffff;
}

.hero p {
    color: #cbd5e1;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background: #17233b;
    border: 1px solid #30415e;
    padding: 18px;
    border-radius: 15px;
}

section[data-testid="stSidebar"] {
    background: #111b30;
}

.stButton button {
    border-radius: 10px;
    font-weight: 700;
}

div[data-testid="stForm"] {
    border: 1px solid #34445e;
    border-radius: 15px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# ================= LOAD MODEL =================

@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ================= HEADER =================

st.markdown("""
<div class="hero">
    <h1>🌳 TreeSense</h1>
    <p>Smart Decision Tree Prediction Dashboard</p>
    <p>Explore machine learning predictions, probabilities and model insights.</p>
</div>
""", unsafe_allow_html=True)


# ================= CHECK MODEL =================

if not MODEL_PATH.exists():

    st.error("Model file not found!")

    st.info("""
    Keep these files in the same folder:

    Decision-Tree/
    ├── app.py
    ├── decision_tree_model.pkl
    └── requirements.txt
    """)

    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()


# ================= MODEL FEATURES =================

HAS_NAMES = hasattr(model, "feature_names_in_")

if HAS_NAMES:
    FEATURES = list(model.feature_names_in_)
else:
    FEATURES = [
        f"Feature {i+1}"
        for i in range(model.n_features_in_)
    ]

TREE = model.steps[-1][1] if hasattr(model, "steps") else model

CLASSES = getattr(model, "classes_", [])

depth = TREE.get_depth() if hasattr(TREE, "get_depth") else "N/A"

leaves = TREE.get_n_leaves() if hasattr(TREE, "get_n_leaves") else "N/A"


def label(value):
    return CLASS_LABELS.get(str(value), str(value))


def convert_value(feature, value):

    text = str(value).strip()

    if not text:
        raise ValueError(f"{feature} cannot be empty.")

    if text in FEATURE_OPTIONS.get(feature, {}):
        return FEATURE_OPTIONS[feature][text]

    try:
        number = float(text)
        return int(number) if number.is_integer() else number
    except ValueError:
        return text


def prepare_data(rows):

    df = pd.DataFrame(rows, columns=FEATURES)

    if HAS_NAMES:
        return df

    return df.to_numpy()


# ================= SIDEBAR =================

with st.sidebar:

    st.title("🌳 TreeSense")

    st.caption("Decision Tree Intelligence")

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Select Section",
        [
            "Dashboard",
            "Prediction",
            "Batch Prediction",
            "Model Insights",
            "About Model"
        ]
    )

    st.divider()

    st.caption("Powered by Python and Scikit-learn")


# ================= DASHBOARD =================

if page == "Dashboard":

    st.title("Dashboard Overview")

    st.write(
        "Welcome to TreeSense. Generate predictions "
        "using your trained Decision Tree model."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Model", type(TREE).__name__)

    col2.metric("Features", len(FEATURES))

    col3.metric("Tree Depth", depth)

    col4.metric("Leaf Nodes", leaves)

    st.divider()

    st.subheader("Available Features")

    st.dataframe(
        pd.DataFrame({"Feature Name": FEATURES}),
        use_container_width=True,
        hide_index=True
    )

    st.info("Navigate to Prediction to generate your first prediction.")


# ================= SINGLE PREDICTION =================

elif page == "Prediction":

    st.title("🎯 Make a Prediction")

    st.write("Enter the required feature values below.")

    with st.form("prediction_form"):

        values = {}

        col1, col2 = st.columns(2)

        for i, feature in enumerate(FEATURES):

            with (col1 if i % 2 == 0 else col2):

                options = FEATURE_OPTIONS.get(feature)

                if options:

                    selected = st.selectbox(
                        feature.replace("_", " ").title(),
                        list(options.keys())
                    )

                    values[feature] = options[selected]

                else:

                    values[feature] = st.text_input(
                        feature.replace("_", " ").title(),
                        placeholder="Enter value"
                    )

        submit = st.form_submit_button(
            "🚀 Predict",
            use_container_width=True
        )

    if submit:

        try:

            row = [
                convert_value(feature, values[feature])
                for feature in FEATURES
            ]

            input_data = prepare_data([row])

            prediction = model.predict(input_data)[0]

            result = label(prediction)

            st.session_state["last_prediction"] = result

            history = st.session_state.get("history", [])

            history.insert(0, result)

            st.session_state["history"] = history[:10]

            st.success("Prediction completed successfully!")

            st.subheader("Prediction Result")

            st.markdown(
                f"""
                <div style="
                    background:#173d3a;
                    padding:25px;
                    border-radius:15px;
                    border:1px solid #2d8274;
                ">
                    <h2 style="color:#5eead4;">{result}</h2>
                    <p style="color:white;">Predicted Class</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                probability_df = pd.DataFrame({
                    "Class": [
                        label(c) for c in CLASSES
                    ],
                    "Probability (%)": [
                        round(float(p) * 100, 2)
                        for p in probabilities
                    ]
                })

                st.subheader("Prediction Probabilities")

                st.dataframe(
                    probability_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.bar_chart(
                    probability_df.set_index("Class")
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")

    st.divider()

    st.subheader("Recent Predictions")

    history = st.session_state.get("history", [])

    if history:

        for i, item in enumerate(history):
            st.write(f"{i+1}. {item}")

        if st.button("Clear History"):
            st.session_state["history"] = []
            st.rerun()

    else:
        st.info("No predictions available yet.")


# ================= BATCH PREDICTION =================

elif page == "Batch Prediction":

    st.title("📁 Batch CSV Prediction")

    st.write("Upload a CSV file containing all required model features.")

    template = pd.DataFrame(columns=FEATURES)

    st.download_button(
        "⬇️ Download CSV Template",
        template.to_csv(index=False),
        file_name="decision_tree_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"]
    )

    if uploaded_file:

        try:

            data = pd.read_csv(uploaded_file)

            st.subheader("Uploaded Dataset")

            st.dataframe(data.head(), use_container_width=True)

            missing = [
                feature for feature in FEATURES
                if feature not in data.columns
            ]

            if missing:

                st.error(f"Missing columns: {missing}")

            else:

                if st.button("Generate Predictions"):

                    rows = []

                    for _, record in data.iterrows():

                        row = [
                            convert_value(
                                feature,
                                "" if pd.isna(record[feature])
                                else record[feature]
                            )
                            for feature in FEATURES
                        ]

                        rows.append(row)

                    input_data = prepare_data(rows)

                    predictions = model.predict(input_data)

                    data["Prediction"] = [
                        label(value) for value in predictions
                    ]

                    st.success(
                        f"Successfully predicted {len(data)} records!"
                    )

                    st.dataframe(
                        data,
                        use_container_width=True
                    )

                    st.download_button(
                        "⬇️ Download Prediction Results",
                        data.to_csv(index=False),
                        file_name="decision_tree_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"CSV Processing Error: {e}")


# ================= MODEL INSIGHTS =================

elif page == "Model Insights":

    st.title("📊 Model Insights")

    st.write("Explore the important features of your Decision Tree model.")

    if hasattr(TREE, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": FEATURES,
            "Importance": TREE.feature_importances_
        })

        importance["Importance (%)"] = (
            importance["Importance"] * 100
        )

        importance = importance.sort_values(
            "Importance",
            ascending=False
        )

        st.subheader("Feature Importance")

        st.bar_chart(
            importance.set_index("Feature")[["Importance (%)"]]
        )

        st.dataframe(
            importance[["Feature", "Importance (%)"]],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.warning("Feature importance is not available for this model.")


# ================= ABOUT MODEL =================

elif page == "About Model":

    st.title("⚙️ Model Information")

    col1, col2 = st.columns(2)

    with col1:

        st.metric("Algorithm", type(TREE).__name__)

        st.metric("Number of Features", len(FEATURES))

    with col2:

        st.metric("Tree Depth", depth)

        st.metric("Leaf Nodes", leaves)

    st.divider()

    st.subheader("Input Features")

    st.write(FEATURES)

    st.subheader("Target Classes")

    st.write([label(c) for c in CLASSES] if len(CLASSES) else "Not available")

    st.caption("TreeSense | Machine Learning Prediction Application")


# ================= FOOTER =================

st.divider()

st.markdown(
    "<center style='color:gray;'>"
    "🌳 TreeSense | Built with Python, Streamlit and Scikit-learn"
    "</center>",
    unsafe_allow_html=True
)
