from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "models" / "model.pkl"
PROFILE_PATH = BASE_DIR / "assets" / "profile.jpg"
EXPECTED_FEATURES = ["Age", "MonthlyIncome"]
EXPECTED_CLASSES = ["No", "Yes"]

st.set_page_config(
    page_title="Okezie | ML Prediction Console",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {
        --navy: #07182e;
        --blue: #1b66ff;
        --cyan: #35c8dc;
        --ink: #10213a;
        --muted: #68768a;
    }
    html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
    .stApp {
        background:
            radial-gradient(circle at 92% 8%, rgba(53, 200, 220, 0.12), transparent 22rem),
            linear-gradient(135deg, #edf3fb 0%, #f8fbff 55%, #edf7f9 100%);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #07182e 0%, #102a4c 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * { color: #f4f7fb; }
    [data-testid="stSidebar"] .block-container { padding-top: 2rem; }
    [data-testid="stHeader"] { background: transparent; }
    .profile-wrap {
        display: flex; flex-direction: column; align-items: center;
        padding: 1.2rem 0 1.4rem;
    }
    .profile-wrap img {
        width: 118px; height: 118px; object-fit: cover;
        object-position: center 22%; border-radius: 50%;
        border: 4px solid rgba(255,255,255,.18);
        box-shadow: 0 16px 36px rgba(0,0,0,.28);
    }
    .profile-name { font-size: 1.32rem; font-weight: 800; margin-top: .85rem; }
    .profile-role { color: #aab9cb !important; font-size: .78rem; letter-spacing: .11em; text-transform: uppercase; }
    .hero {
        background: linear-gradient(120deg, #091d38 0%, #12416d 58%, #167d95 100%);
        border-radius: 22px; padding: 2rem 2.2rem; color: white;
        box-shadow: 0 18px 50px rgba(23, 63, 105, .16);
        margin-bottom: 1.2rem;
    }
    .hero h1 { margin: 0; font-size: 2.15rem; letter-spacing: -.04em; }
    .hero p { margin: .5rem 0 0; color: #cbd9e8; max-width: 650px; }
    .status-pill {
        display: inline-flex; align-items: center; gap: .45rem;
        background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.12);
        border-radius: 999px; padding: .44rem .75rem; font-size: .78rem;
    }
    .status-dot { width: 8px; height: 8px; background: #65dfa2; border-radius: 50%; box-shadow: 0 0 12px #65dfa2; }
    .section-card {
        background: rgba(255,255,255,.94); border: 1px solid #e5edf7;
        border-radius: 18px; padding: 1.35rem; box-shadow: 0 8px 28px rgba(31,67,103,.07);
    }
    [data-testid="stMetric"] {
        background: white; border: 1px solid #e5edf7; border-radius: 16px;
        padding: 1rem 1.1rem; box-shadow: 0 8px 24px rgba(31,67,103,.05);
    }
    [data-testid="stMetricLabel"] { color: var(--muted); }
    [data-testid="stMetricValue"] { color: var(--ink); }
    .stButton > button {
        width: 100%; border: 0; border-radius: 12px; padding: .72rem 1.2rem;
        background: linear-gradient(135deg, #1768e8, #23a9c2);
        color: white; font-weight: 800; box-shadow: 0 10px 24px rgba(27,102,255,.22);
    }
    .stButton > button:hover { border: 0; color: white; filter: brightness(1.04); }
    .risk-high { color: #dc2f4f; }
    .risk-low { color: #16866a; }
    div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading model artifact...")
def load_model(path: Path):
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at '{path}'. "
            "Ensure 'models/model.pkl' is committed to the repository."
        )
    model = joblib.load(path)
    if not hasattr(model, "predict"):
        raise TypeError("Loaded artifact does not implement a .predict() method.")
    return model


def get_features(model) -> list[str]:
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return EXPECTED_FEATURES


def get_classes(model) -> list[str]:
    if hasattr(model, "classes_"):
        return [str(c) for c in model.classes_]
    return EXPECTED_CLASSES


def prepare_batch_df(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = [col for col in features if col not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV is missing required columns: {missing}")
    X = df[features].apply(pd.to_numeric, errors="coerce")
    if X.isna().any().any():
        raise ValueError(
            "Batch input contains non-numeric or missing values in required feature columns."
        )
    return X


try:
    model = load_model(MODEL_PATH)
except Exception as exc:
    st.error(f"Failed to load model: {exc}")
    st.stop()

features = get_features(model)
classes = get_classes(model)
trained_version = getattr(model, "_sklearn_version", "unknown")

with st.sidebar:
    st.markdown('<div style="text-align:center;padding-top:.2rem;">', unsafe_allow_html=True)
    st.image(str(PROFILE_PATH), width=118)
    st.markdown(
        '<div class="profile-name">Okezie</div>'
        '<div class="profile-role">Machine Learning Engineer</div>',
        unsafe_allow_html=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)
    st.divider()
    st.caption("MODEL STATUS")
    st.markdown('<span class="status-pill"><span class="status-dot"></span> Production ready</span>', unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("MODEL DETAILS")
    st.write(f"**Estimator**  \n`{type(model).__name__}`")
    st.write(f"**Algorithm**  \nLogistic Regression")
    st.write(f"**Runtime**  \nscikit-learn `{sklearn.__version__}`")
    if trained_version != "unknown":
        st.write(f"**Training version**  \n`{trained_version}`")

st.markdown(
    """
    <div class="hero">
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;">
            <div>
                <h1>Customer Prediction Console</h1>
                <p>Make fast, explainable customer classification decisions using a deployed logistic regression model.</p>
            </div>
            <div class="status-pill"><span class="status-dot"></span> Live</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_single, tab_batch, tab_inspect = st.tabs(
    ["Prediction Workspace", "Batch Scoring", "Model Inspector"]
)

with tab_single:
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Customer Profile")
        st.caption("Enter customer attributes to generate an instant prediction.")
        age = st.slider("Age", min_value=18, max_value=100, value=35, step=1)
        monthly_income = st.number_input(
            "Monthly Income",
            min_value=0.0,
            max_value=1_000_000.0,
            value=5000.0,
            step=500.0,
            help="Enter the customer's monthly income.",
        )
        st.markdown("<br>", unsafe_allow_html=True)
        predict_clicked = st.button("Run Prediction", type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.subheader("Prediction Result")
        if "prediction_result" not in st.session_state:
            st.session_state.prediction_result = None

        if predict_clicked:
            input_df = pd.DataFrame([[float(age), float(monthly_income)]], columns=features)
            pred_label = str(model.predict(input_df)[0])
            positive_probability = None
            probabilities = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                for index, class_name in enumerate(classes):
                    if str(class_name).lower() in {"yes", "1", "true", "positive"}:
                        positive_probability = float(probabilities[index])
                if positive_probability is None:
                    positive_probability = float(probabilities[-1])
            st.session_state.prediction_result = (pred_label, positive_probability, probabilities)

        result = st.session_state.prediction_result
        if result is None:
            st.info("Configure the customer profile and run a prediction.")
        else:
            pred_label, positive_probability, probabilities = result
            if pred_label.lower() in {"yes", "1", "true", "positive"}:
                st.markdown('<div class="risk-high">', unsafe_allow_html=True)
                st.metric("Predicted Class", pred_label)
                st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.markdown('<div class="risk-low">', unsafe_allow_html=True)
                st.metric("Predicted Class", pred_label)
                st.markdown("</div>", unsafe_allow_html=True)

            if positive_probability is not None:
                st.metric("Confidence", f"{positive_probability:.1%}")
                prob_df = pd.DataFrame(
                    {"Class": classes, "Probability": probabilities}
                )
                st.dataframe(
                    prob_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Probability": st.column_config.ProgressColumn(
                            "Probability", format=".1%", min_value=0, max_value=1
                        )
                    },
                )
        st.markdown("</div>", unsafe_allow_html=True)

with tab_batch:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Batch Customer Scoring")
    st.caption(f"Upload a CSV containing `{', '.join(features)}`.")
    uploaded = st.file_uploader("Upload customer dataset", type=["csv"])
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            X_batch = prepare_batch_df(raw_df, features)
            preds = model.predict(X_batch)
            result_df = raw_df.copy()
            result_df["predicted_class"] = preds

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_batch)
                for idx, cls_name in enumerate(classes):
                    result_df[f"prob_{cls_name}"] = probs[:, idx]

            metric1, metric2 = st.columns(2)
            metric1.metric("Rows processed", f"{len(result_df):,}")
            metric2.metric("Prediction classes", len(set(map(str, preds))))
            st.dataframe(result_df, use_container_width=True)
            st.download_button(
                "Download Prediction Report",
                data=result_df.to_csv(index=False).encode("utf-8"),
                file_name="customer_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")
    st.markdown("</div>", unsafe_allow_html=True)

with tab_inspect:
    st.markdown('<div class="section-card">', unsafe_allow_html=True)
    st.subheader("Model Insight")
    col1, col2, col3 = st.columns(3)
    col1.metric("Estimator", type(model).__name__)
    col2.metric("Input Features", len(features))
    col3.metric("Output Classes", len(classes))

    if hasattr(model, "intercept_"):
        st.markdown("#### Model Intercept")
        st.code(np.asarray(model.intercept_).ravel())

    if hasattr(model, "coef_"):
        st.markdown("#### Feature Coefficients")
        coef_arr = np.asarray(model.coef_)
        if coef_arr.ndim == 1:
            coef_df = pd.DataFrame({"Feature": features, "Coefficient": coef_arr})
        else:
            coef_df = pd.DataFrame(coef_arr.T, index=features)
            coef_df.columns = classes[: coef_arr.shape[0]]
            coef_df.index.name = "Feature"
            coef_df = coef_df.reset_index()
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

    if trained_version != "unknown" and sklearn.__version__ != trained_version:
        st.warning(
            f"Runtime scikit-learn ({sklearn.__version__}) differs from the saved "
            f"training version ({trained_version})."
        )
    st.markdown("</div>", unsafe_allow_html=True)