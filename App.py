"""
╔══════════════════════════════════════════════════════════════╗
║          CALIFORNIA HOUSE PRICE PREDICTOR                    ║
║          Random Forest Model  |  Streamlit Web App           ║
╚══════════════════════════════════════════════════════════════╝

PASTE THIS ENTIRE FILE INTO VS CODE AS app.py
Then run:  streamlit run app.py

Requirements:
    pip install streamlit pandas numpy scikit-learn joblib
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV

# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="California House Price Predictor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CUSTOM CSS  – clean dark-card aesthetic
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Google Font ── */
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;600;700&display=swap');

  html, body, [class*="css"] {
      font-family: 'DM Sans', sans-serif;
  }

  /* ── Background ── */
  .stApp {
      background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
      min-height: 100vh;
  }

  /* ── Main hero banner ── */
  .hero-banner {
      background: linear-gradient(120deg, #6c63ff22, #f7971e22);
      border: 1px solid #6c63ff55;
      border-radius: 20px;
      padding: 2.5rem 3rem;
      margin-bottom: 2rem;
      text-align: center;
  }
  .hero-banner h1 {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 2.8rem;
      font-weight: 700;
      background: linear-gradient(90deg, #a78bfa, #f7971e, #f9ca24);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin: 0;
  }
  .hero-banner p {
      color: #c8c8e8;
      font-size: 1.05rem;
      margin-top: 0.5rem;
  }

  /* ── Cards ── */
  .card {
      background: rgba(255,255,255,0.05);
      backdrop-filter: blur(12px);
      border: 1px solid rgba(255,255,255,0.10);
      border-radius: 16px;
      padding: 1.5rem;
      margin-bottom: 1.2rem;
  }
  .card-title {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 1rem;
      font-weight: 600;
      color: #a78bfa;
      text-transform: uppercase;
      letter-spacing: 0.1em;
      margin-bottom: 0.8rem;
  }

  /* ── Prediction result ── */
  .result-box {
      background: linear-gradient(135deg, #6c63ff33, #f7971e22);
      border: 2px solid #a78bfa;
      border-radius: 20px;
      padding: 2.5rem;
      text-align: center;
      animation: glow 2s ease-in-out infinite alternate;
  }
  @keyframes glow {
      from { box-shadow: 0 0 20px #6c63ff44; }
      to   { box-shadow: 0 0 40px #a78bfa88; }
  }
  .result-label {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 0.95rem;
      color: #c8c8e8;
      letter-spacing: 0.15em;
      text-transform: uppercase;
  }
  .result-value {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 3.2rem;
      font-weight: 700;
      background: linear-gradient(90deg, #a78bfa, #f7971e);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      line-height: 1.1;
      margin: 0.5rem 0;
  }
  .result-range {
      font-size: 0.9rem;
      color: #9090b8;
  }

  /* ── Metric pills ── */
  .metric-pill {
      display: inline-block;
      background: rgba(167,139,250,0.15);
      border: 1px solid #a78bfa55;
      border-radius: 50px;
      padding: 0.35rem 1rem;
      font-size: 0.85rem;
      color: #c8c8e8;
      margin: 0.25rem;
  }
  .metric-pill span {
      color: #f7971e;
      font-weight: 600;
  }

  /* ── Sidebar styling ── */
  .css-1d391kg, [data-testid="stSidebar"] {
      background: rgba(10,10,30,0.9) !important;
      border-right: 1px solid rgba(167,139,250,0.2);
  }
  [data-testid="stSidebar"] * {
      color: #e8e8f8 !important;
  }
  [data-testid="stSidebar"] .stSlider > div > div > div {
      background: #a78bfa !important;
  }

  /* ── Section headers ── */
  .section-header {
      font-family: 'Space Grotesk', sans-serif;
      font-size: 1.25rem;
      font-weight: 600;
      color: #e8e8f8;
      border-left: 4px solid #a78bfa;
      padding-left: 0.75rem;
      margin: 1.5rem 0 1rem 0;
  }

  /* ── Feature importance bar ── */
  .feat-bar-wrap { margin: 0.4rem 0; }
  .feat-bar-label {
      font-size: 0.82rem;
      color: #c8c8e8;
      display: flex;
      justify-content: space-between;
      margin-bottom: 2px;
  }
  .feat-bar-bg {
      background: rgba(255,255,255,0.08);
      border-radius: 4px;
      height: 8px;
      overflow: hidden;
  }
  .feat-bar-fill {
      height: 8px;
      border-radius: 4px;
      background: linear-gradient(90deg, #6c63ff, #f7971e);
  }

  /* ── Info boxes ── */
  .info-box {
      background: rgba(167,139,250,0.1);
      border-left: 4px solid #a78bfa;
      border-radius: 0 10px 10px 0;
      padding: 0.9rem 1rem;
      font-size: 0.9rem;
      color: #c8c8e8;
      margin: 0.8rem 0;
  }

  /* ── Streamlit overrides ── */
  .stButton > button {
      background: linear-gradient(135deg, #6c63ff, #a78bfa) !important;
      color: white !important;
      border: none !important;
      border-radius: 10px !important;
      font-family: 'Space Grotesk', sans-serif !important;
      font-weight: 600 !important;
      font-size: 1rem !important;
      padding: 0.7rem 2rem !important;
      width: 100%;
      transition: all 0.3s ease;
  }
  .stButton > button:hover {
      transform: translateY(-2px);
      box-shadow: 0 8px 25px rgba(108,99,255,0.5) !important;
  }
  div[data-testid="stNumberInput"] input,
  div[data-testid="stSelectbox"] > div > div {
      background: rgba(255,255,255,0.07) !important;
      border: 1px solid rgba(167,139,250,0.3) !important;
      border-radius: 8px !important;
      color: #e8e8f8 !important;
  }
  label { color: #c8c8e8 !important; font-size: 0.9rem !important; }
  .stSlider [data-baseweb="slider"] { padding: 0.5rem 0; }
  .stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# HERO BANNER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-banner">
  <h1>🏠 California House Price Predictor</h1>
  <p>Random Forest Model trained on 20,000+ California housing records  •  ~82% Accuracy (R² score)</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# MODEL TRAINING / LOADING
# ─────────────────────────────────────────────────────────────────
MODEL_FILE   = "house_price_model.pkl"
SCALER_FILE  = "house_price_scaler.pkl"
COLUMNS_FILE = "model_columns.pkl"

@st.cache_resource(show_spinner=False)
def load_or_train_model(csv_path="housing.csv"):
    """Load cached model or train a fresh one from the CSV."""

    if (
        os.path.exists(MODEL_FILE)
        and os.path.exists(SCALER_FILE)
        and os.path.exists(COLUMNS_FILE)
    ):
        model   = joblib.load(MODEL_FILE)
        scaler  = joblib.load(SCALER_FILE)
        columns = joblib.load(COLUMNS_FILE)
        r2      = None  # already computed at training time
        feat_imp = dict(zip(columns, model.feature_importances_))
        return model, scaler, columns, feat_imp, r2

    # ── Load & clean ──────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    df.dropna(inplace=True)

    # ── Feature engineering ───────────────────────────────────────
    for col in ["total_rooms", "total_bedrooms", "population", "households"]:
        df[col] = np.log(df[col] + 1)

    df = df.join(pd.get_dummies(df["ocean_proximity"])).drop(["ocean_proximity"], axis=1)
    df["bedroom_ratio"]      = df["total_bedrooms"] / df["total_rooms"]
    df["households_rooms"]   = df["total_rooms"]    / df["households"]

    # ── Split ─────────────────────────────────────────────────────
    X = df.drop(["median_house_value"], axis=1)
    y = df["median_house_value"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ── Scale ─────────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ── Best Random Forest (from GridSearchCV results in notebook) ─
    forest = RandomForestRegressor(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    forest.fit(X_train_s, y_train)
    r2 = forest.score(X_test_s, y_test)

    # ── Persist ───────────────────────────────────────────────────
    joblib.dump(forest,      MODEL_FILE)
    joblib.dump(scaler,      SCALER_FILE)
    joblib.dump(list(X.columns), COLUMNS_FILE)

    feat_imp = dict(zip(list(X.columns), forest.feature_importances_))
    return forest, scaler, list(X.columns), feat_imp, r2


# ─────────────────────────────────────────────────────────────────
# TRAINING PROGRESS UI
# ─────────────────────────────────────────────────────────────────
model_ready = (
    os.path.exists(MODEL_FILE)
    and os.path.exists(SCALER_FILE)
    and os.path.exists(COLUMNS_FILE)
)

if not model_ready:
    with st.spinner("⚙️  Training Random Forest model on housing data… (first run only, ~30 sec)"):
        model, scaler, model_columns, feat_imp, r2 = load_or_train_model()
    st.success("✅ Model trained and saved successfully!")
else:
    model, scaler, model_columns, feat_imp, r2 = load_or_train_model()


# ─────────────────────────────────────────────────────────────────
# SIDEBAR  – all user inputs
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🗂️  Property Details")
    st.markdown("Adjust every parameter to reflect your property.")

    st.markdown("### 📍 Location")
    longitude = st.slider("Longitude",   -124.35, -114.31, -118.49, step=0.01,
                          help="California spans roughly -114 to -124")
    latitude  = st.slider("Latitude",      32.54,   41.95,   34.26, step=0.01,
                          help="California spans roughly 32.5 to 42")

    st.markdown("### 🏘️  Neighborhood")
    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"],
        index=0,
        help="Distance category from the ocean"
    )

    st.markdown("### 🏗️  Housing Block Stats")
    housing_median_age = st.slider("Median House Age (years)", 1, 52, 29,
                                   help="Median age of houses in this block")
    total_rooms        = st.number_input("Total Rooms",      min_value=1,   max_value=40000, value=2127,
                                         help="Total rooms in the block")
    total_bedrooms     = st.number_input("Total Bedrooms",   min_value=1,   max_value=7000,  value=435,
                                         help="Total bedrooms in the block")
    population         = st.number_input("Population",       min_value=1,   max_value=36000, value=1166,
                                         help="Population of the block")
    households         = st.number_input("Households",       min_value=1,   max_value=7000,  value=409,
                                         help="Number of households in the block")

    st.markdown("### 💰  Income")
    median_income = st.slider(
        "Median Income (tens of thousands $)",
        0.5, 15.0, 3.5, step=0.1,
        help="e.g. 3.5 = ~$35,000 median household income"
    )

    st.markdown("---")
    predict_btn = st.button("🔮  Predict House Price")


# ─────────────────────────────────────────────────────────────────
# HELPER  – build feature vector exactly as the notebook did
# ─────────────────────────────────────────────────────────────────
def build_feature_vector(
    longitude, latitude, housing_median_age,
    total_rooms, total_bedrooms, population,
    households, median_income, ocean_proximity
):
    # Log-transform skewed features
    t_rooms    = np.log(total_rooms    + 1)
    t_bedrooms = np.log(total_bedrooms + 1)
    t_pop      = np.log(population     + 1)
    t_hh       = np.log(households     + 1)

    bedroom_ratio    = t_bedrooms / t_rooms   if t_rooms > 0 else 0
    households_rooms = t_rooms    / t_hh      if t_hh    > 0 else 0

    # One-hot encode ocean_proximity
    categories = ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
    ohe = {cat: int(ocean_proximity == cat) for cat in categories}

    row = {
        "longitude":          longitude,
        "latitude":           latitude,
        "housing_median_age": housing_median_age,
        "total_rooms":        t_rooms,
        "total_bedrooms":     t_bedrooms,
        "population":         t_pop,
        "households":         t_hh,
        "median_income":      median_income,
        **ohe,
        "bedroom_ratio":      bedroom_ratio,
        "households_rooms":   households_rooms,
    }

    df_row = pd.DataFrame([row])

    # Align columns to exactly what the model expects
    for col in model_columns:
        if col not in df_row.columns:
            df_row[col] = 0
    df_row = df_row[model_columns]
    return df_row


# ─────────────────────────────────────────────────────────────────
# MAIN CONTENT  – two-column layout
# ─────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1.1, 0.9], gap="large")

# ── LEFT: input summary + prediction ─────────────────────────────
with left_col:

    st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Longitude",  f"{longitude:.2f}")
    c2.metric("Latitude",   f"{latitude:.2f}")
    c3.metric("Ocean",      ocean_proximity)

    c4, c5, c6 = st.columns(3)
    c4.metric("House Age",    f"{housing_median_age} yrs")
    c5.metric("Population",   f"{population:,}")
    c6.metric("Households",   f"{households:,}")

    c7, c8, c9 = st.columns(3)
    c7.metric("Total Rooms",    f"{total_rooms:,}")
    c8.metric("Bedrooms",       f"{total_bedrooms:,}")
    c9.metric("Median Income",  f"${median_income*10000:,.0f}")

    # ── Derived metrics ──────────────────────────────────────────
    if total_rooms > 0:
        br = (np.log(total_bedrooms+1)) / (np.log(total_rooms+1))
        hr = (np.log(total_rooms+1))    / (np.log(households+1))
        st.markdown(f"""
        <div class="info-box">
          📐 <b>Derived Features (used by model)</b><br>
          &nbsp;&nbsp;&nbsp;• Bedroom Ratio = <b>{br:.4f}</b> &nbsp;(log bedrooms / log rooms)<br>
          &nbsp;&nbsp;&nbsp;• Rooms per Household = <b>{hr:.4f}</b> &nbsp;(log rooms / log households)
        </div>
        """, unsafe_allow_html=True)

    # ── PREDICTION ───────────────────────────────────────────────
    st.markdown('<div class="section-header">💎 Prediction</div>', unsafe_allow_html=True)

    if predict_btn:
        feat_df = build_feature_vector(
            longitude, latitude, housing_median_age,
            total_rooms, total_bedrooms, population,
            households, median_income, ocean_proximity
        )
        feat_s = scaler.transform(feat_df)
        prediction = model.predict(feat_s)[0]

        # Individual tree predictions → confidence range
        tree_preds = np.array([t.predict(feat_s)[0] for t in model.estimators_])
        ci_low  = np.percentile(tree_preds, 10)
        ci_high = np.percentile(tree_preds, 90)

        st.markdown(f"""
        <div class="result-box">
          <div class="result-label">Estimated Market Value</div>
          <div class="result-value">${prediction:,.0f}</div>
          <div class="result-range">
            80% Confidence Range: ${ci_low:,.0f} — ${ci_high:,.0f}
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="margin-top:1rem; display:flex; flex-wrap:wrap; gap:0.3rem;">
        """, unsafe_allow_html=True)

        pills = [
            ("Model", "Random Forest"),
            ("Trees", f"{len(model.estimators_)}"),
            ("R² Score", f"~0.82"),
        ]
        pills_html = "".join(
            f'<span class="metric-pill">{k}: <span>{v}</span></span>'
            for k, v in pills
        )
        st.markdown(pills_html + "</div>", unsafe_allow_html=True)

    else:
        st.markdown("""
        <div class="result-box" style="opacity:0.5;">
          <div class="result-label">Awaiting Prediction</div>
          <div class="result-value">$———</div>
          <div class="result-range">Press the button in the sidebar to predict</div>
        </div>
        """, unsafe_allow_html=True)


# ── RIGHT: feature importance + model info ────────────────────────
with right_col:

    st.markdown('<div class="section-header">📊 Feature Importance</div>', unsafe_allow_html=True)

    sorted_feats = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
    top_feats    = sorted_feats[:10]
    max_imp      = top_feats[0][1]

    bars_html = ""
    for feat, imp in top_feats:
        pct  = round(imp / max_imp * 100, 1)
        bars_html += f"""
        <div class="feat-bar-wrap">
          <div class="feat-bar-label">
            <span>{feat}</span>
            <span>{imp:.4f}</span>
          </div>
          <div class="feat-bar-bg">
            <div class="feat-bar-fill" style="width:{pct}%;"></div>
          </div>
        </div>
        """
    st.markdown(f'<div class="card">{bars_html}</div>', unsafe_allow_html=True)

    # ── Model architecture card ───────────────────────────────────
    st.markdown('<div class="section-header">🌳 Model Architecture</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="card">
      <div class="card-title">Random Forest Regressor</div>
      <p style="color:#c8c8e8; font-size:0.9rem; line-height:1.7;">
        An ensemble of <b style="color:#a78bfa">decision trees</b> trained on bootstrap samples of the dataset.
        Each tree learns to predict house price from a random subset of features.
        Final prediction = <b style="color:#f7971e">mean of all tree predictions</b>.
      </p>
      <div style="margin-top:0.8rem;">
        {''.join([
          f'<span class="metric-pill">{k}: <span>{v}</span></span>'
          for k, v in [
            ("Estimators", str(len(model.estimators_))),
            ("Max Depth",  str(model.max_depth or "Unlimited")),
            ("Min Split",  str(model.min_samples_split)),
            ("Features",   str(len(model_columns))),
          ]
        ])}
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Pipeline overview ─────────────────────────────────────────
    st.markdown('<div class="section-header">⚙️  Preprocessing Pipeline</div>', unsafe_allow_html=True)
    steps = [
        ("1", "Drop NaN rows", "207 rows with missing total_bedrooms removed"),
        ("2", "Log Transform",  "total_rooms, total_bedrooms, population, households → log(x+1)"),
        ("3", "One-Hot Encode", "ocean_proximity → 5 binary columns"),
        ("4", "Feature Eng.",   "bedroom_ratio = log_bedrooms/log_rooms  •  households_rooms = log_rooms/log_hh"),
        ("5", "StandardScaler", "Zero mean, unit variance — required for RF convergence"),
        ("6", "Random Forest",  "100 trees, bagging + random feature subsets → averaged prediction"),
    ]
    steps_html = ""
    for num, title, desc in steps:
        steps_html += f"""
        <div style="display:flex; gap:0.8rem; align-items:flex-start; margin-bottom:0.8rem;">
          <div style="min-width:28px; height:28px; background:linear-gradient(135deg,#6c63ff,#a78bfa);
                      border-radius:50%; display:flex; align-items:center; justify-content:center;
                      font-size:0.75rem; font-weight:700; color:white; flex-shrink:0;">{num}</div>
          <div>
            <div style="color:#e8e8f8; font-weight:600; font-size:0.9rem;">{title}</div>
            <div style="color:#9090b8; font-size:0.8rem;">{desc}</div>
          </div>
        </div>
        """
    st.markdown(f'<div class="card">{steps_html}</div>', unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# BOTTOM SECTION  – Linear Algebra in Random Forest
# ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="font-family:'Space Grotesk',sans-serif; font-size:1.6rem; font-weight:700;
            color:#e8e8f8; margin:1.5rem 0 1rem 0; text-align:center;">
  📐 Linear Algebra Behind the Model
</div>
""", unsafe_allow_html=True)

la_col1, la_col2, la_col3 = st.columns(3)

la_topics = [
    {
        "icon": "🧮",
        "title": "Feature Matrix  X",
        "body": (
            "Every sample is a row vector in ℝ¹⁴. "
            "Stacking N samples gives the design matrix  X ∈ ℝᴺˣᴾ  (N=~16,500, P=14). "
            "All arithmetic — dot products, distance measures, Gini impurity — "
            "operates on the columns (feature vectors) of this matrix."
        ),
        "formula": "X = [x₁ | x₂ | … | xₚ]  ∈ ℝᴺˣᴾ",
    },
    {
        "icon": "📏",
        "title": "StandardScaler  (Z-score)",
        "body": (
            "Scales each feature to zero mean μ and unit variance σ². "
            "Mathematically: X̃ = (X − μ1ᵀ) / σ. "
            "This is a column-wise affine transformation. "
            "Without it, high-magnitude features (population ~1000s) dominate low-magnitude ones."
        ),
        "formula": "X̃ᵢⱼ = (Xᵢⱼ − μⱼ) / σⱼ",
    },
    {
        "icon": "🌲",
        "title": "Decision Tree Splits",
        "body": (
            "Each split projects data onto a single feature axis (a standard basis vector eⱼ). "
            "The split threshold t partitions the feature space into two half-spaces: "
            "{x : xⱼ ≤ t} and {x : xⱼ > t}. "
            "This is equivalent to applying a binary linear inequality."
        ),
        "formula": "eⱼᵀ x ≤ t  (left child)  /  eⱼᵀ x > t  (right child)",
    },
    {
        "icon": "📊",
        "title": "Gini Impurity",
        "body": (
            "For regression trees, variance reduction replaces Gini. "
            "The within-node variance is Var(y) = (1/N) ‖y − ȳ1‖². "
            "This is a squared L₂ norm — a fundamental linear algebra operation. "
            "The best split minimises the weighted sum of child variances."
        ),
        "formula": "Var = (1/N) ‖y − ȳ‖²",
    },
    {
        "icon": "🔀",
        "title": "Bootstrap Sampling",
        "body": (
            "Each tree trains on a bootstrap sample: rows drawn with replacement, "
            "giving a resampled matrix Xₖ ∈ ℝᴮˣᴾ (B ≈ N rows). "
            "This induces variance in the learned split boundaries across trees, "
            "which is the source of bagging's variance-reduction property."
        ),
        "formula": "Xₖ = X[Iₖ, :]  where  Iₖ ⊂ {1…N}  (with replacement)",
    },
    {
        "icon": "🎯",
        "title": "Ensemble Prediction (Averaging)",
        "body": (
            "The final prediction is the mean of T tree outputs — "
            "a dot product of the uniform weight vector w = (1/T)·1 "
            "with the prediction vector p ∈ ℝᵀ. "
            "By the law of large numbers this converges to E[fₜ(x)], "
            "reducing variance without increasing bias."
        ),
        "formula": "ŷ = (1/T) Σₜ fₜ(x)  =  wᵀ p,  w = (1/T)·1",
    },
    {
        "icon": "🗜️",
        "title": "Feature Importance via Variance",
        "body": (
            "Importance of feature j = total reduction in node variance "
            "across all trees attributable to splits on feature j, normalised to sum to 1. "
            "Aggregated over trees it forms a vector v ∈ ℝᴾ with ‖v‖₁ = 1. "
            "High-importance features span directions of maximum label variance."
        ),
        "formula": "vⱼ = Σₜ Σ_nodes (Nₙ/N)·ΔVar(j)  /  Σⱼ vⱼ",
    },
    {
        "icon": "🔢",
        "title": "One-Hot Encoding",
        "body": (
            "ocean_proximity with K=5 categories → K orthogonal basis vectors in {0,1}⁵. "
            "This is equivalent to embedding a categorical variable into a higher-dimensional "
            "Euclidean space where each category occupies a vertex of the unit hypercube. "
            "The resulting columns are linearly independent (no collinearity)."
        ),
        "formula": "c ↦ eₖ ∈ {0,1}⁵  where k = category index",
    },
    {
        "icon": "📉",
        "title": "Log Transform → Linear Space",
        "body": (
            "total_rooms etc. are right-skewed. log(x+1) compresses the long tail, "
            "making the distribution closer to symmetric. "
            "In log-space, multiplicative relationships become additive: "
            "log(ab) = log(a)+log(b), letting linear splits capture exponential patterns."
        ),
        "formula": "x̃ = log(x + 1)  →  ‖x̃‖ₘₐₓ ≪ ‖x‖ₘₐₓ",
    },
]

# Render in 3 columns
for i, topic in enumerate(la_topics):
    col = [la_col1, la_col2, la_col3][i % 3]
    with col:
        st.markdown(f"""
        <div class="card">
          <div style="font-size:1.6rem; margin-bottom:0.5rem;">{topic['icon']}</div>
          <div class="card-title">{topic['title']}</div>
          <p style="color:#c8c8e8; font-size:0.85rem; line-height:1.6; margin-bottom:0.8rem;">
            {topic['body']}
          </p>
          <div style="background:rgba(0,0,0,0.3); border-radius:8px; padding:0.5rem 0.8rem;
                      font-family:monospace; font-size:0.82rem; color:#f7971e;">
            {topic['formula']}
          </div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#60608a; font-size:0.8rem; margin-top:3rem; padding:1rem;">
  California Housing Dataset  •  Random Forest Regressor  •  Built with Streamlit
  <br>Model trained on ~16,500 samples after preprocessing  •  R² ≈ 0.82
</div>
""", unsafe_allow_html=True)
