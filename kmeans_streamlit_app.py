import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Customer Segmentation | K-Means",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_THEME = st.get_option("theme.base") or "light"
PLOTLY_TEMPLATE = "plotly_dark" if APP_THEME == "dark" else "plotly_white"

st.markdown("""
<style>
    /* Use Streamlit theme variables so the app follows light/dark mode. */
    .stApp {
        background: var(--background-color);
        color: var(--text-color);
    }
    [data-testid="stSidebar"] {
        background: var(--secondary-background-color);
    }
    [data-testid="stSidebar"] * {
        color: var(--text-color);
    }
    .hero {
        padding: 27px 30px;
        border-radius: 18px;
        color: #ffffff;
        background: linear-gradient(120deg,#172554 0%,#3730a3 55%,#6d28d9 100%);
        margin-bottom: 22px;
    }
    .hero h1 { color: #ffffff; margin: 0; font-size: 2.15rem; }
    .hero p { color: #e0e7ff; margin: 8px 0 0; font-size: 1rem; }
    div[data-testid="stMetric"] {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border: 1px solid var(--border-color);
        padding: 15px;
        border-radius: 13px;
        box-shadow: none;
    }
    .section-title { font-size: 1.2rem; font-weight: 700; margin: 8px 0 12px; }
    .hint {
        padding: 12px 15px;
        border-radius: 10px;
        background: var(--secondary-background-color);
        border-left: 4px solid #6366f1;
        color: var(--text-color);
        margin: 8px 0 16px;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: var(--secondary-background-color);
        color: var(--text-color);
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)

DATA_FILE = "customer_segments.csv"

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_FILE)
    data = data.drop_duplicates().copy()

    data["annual_income_lakh"] = (
        data["annual_income_lakh"].astype(str)
        .str.replace("LPA", "", regex=False).str.strip()
    )
    data["annual_income_lakh"] = pd.to_numeric(data["annual_income_lakh"], errors="coerce")

    data["age"] = (
        data["age"].astype(str).str.replace("yrs", "", regex=False).str.strip()
    )
    data["age"] = pd.to_numeric(data["age"], errors="coerce")

    data["spending_score"] = pd.to_numeric(data["spending_score"], errors="coerce")
    data["visits_per_month"] = pd.to_numeric(data["visits_per_month"], errors="coerce")

    data = data[data["spending_score"].between(1, 100)].copy()
    data["annual_income_lakh"] = data["annual_income_lakh"].fillna(
        data["annual_income_lakh"].median()
    )
    data["age"] = data["age"].fillna(data["age"].median())
    data["gender"] = data["gender"].astype(str).str.strip().str.capitalize()
    data["gender"] = data["gender"].replace({"M": "Male", "F": "Female"})
    data["city"] = data["city"].astype(str).str.strip().str.title()
    data["visits_per_month"] = data["visits_per_month"].fillna(
        data["visits_per_month"].median()
    )
    return data

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the default dataset `{DATA_FILE}`. Make sure it is in the same folder as this app.")
    st.exception(exc)
    st.stop()

st.sidebar.markdown("## 🎛️ Control Panel")
st.sidebar.caption("K-Means model settings")
k = st.sidebar.slider("Number of clusters (K)", min_value=2, max_value=10, value=5)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=42, step=1)
n_init = st.sidebar.select_slider("Model initializations (n_init)", options=[5, 10, 15, 20], value=10)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Dataset")
st.sidebar.success("customer_segments.csv loaded automatically")
st.sidebar.caption("File upload is disabled. The bundled CSV is used by default.")

features = ["annual_income_lakh", "spending_score"]
X = df[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = KMeans(n_clusters=int(k), random_state=int(random_state), n_init=int(n_init))
df["cluster"] = model.fit_predict(X_scaled)
centres = scaler.inverse_transform(model.cluster_centers_)
silhouette = silhouette_score(X_scaled, df["cluster"]) if df["cluster"].nunique() > 1 else np.nan

segment_names = {
    0: "VIP",
    1: "Young Spenders",
    2: "Careful Buyers",
    3: "Savers",
    4: "Regular Customers"
}
df["segment"] = df["cluster"].map(segment_names).fillna(
    df["cluster"].apply(lambda value: f"Cluster {value}")
)

st.markdown("""
<div class="hero">
    <h1>🎯 Customer Segmentation Studio</h1>
    <p>Discover customer groups, compare spending behaviour, and explore K-Means clustering.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total customers", f"{len(df):,}")
m2.metric("Clusters", int(k))
m3.metric("Model inertia", f"{model.inertia_:,.1f}")
m4.metric("Silhouette score", f"{silhouette:.3f}" if not np.isnan(silhouette) else "N/A")

st.markdown('<div class="hint">The model uses <b>annual_income_lakh</b> and <b>spending_score</b> as its clustering features. Age, city, gender, and monthly visits are used for customer profiling.</div>', unsafe_allow_html=True)

tab_overview, tab_clusters, tab_elbow, tab_data, tab_predict = st.tabs([
    "📊 Overview", "🧩 Cluster Analysis", "📉 Elbow Method", "🗂️ Dataset", "🔮 Predict Customer"
])

with tab_overview:
    left, right = st.columns([1.55, 1])
    with left:
        st.subheader("Customer segments")
        fig = px.scatter(
            df, x="annual_income_lakh", y="spending_score",
            color="segment", hover_data=["customer_id", "age", "gender", "city", "visits_per_month"],
            labels={"annual_income_lakh": "Annual income (₹ lakh)", "spending_score": "Spending score"},
            title="Income vs. spending behaviour", template=PLOTLY_TEMPLATE
        )
        fig.add_trace(go.Scatter(
            x=centres[:, 0], y=centres[:, 1], mode="markers",
            marker=dict(symbol="x", size=17, color=("#f8fafc" if APP_THEME == "dark" else "#111827"), line=dict(width=2)),
            name="Centroids"
        ))
        fig.update_layout(height=480, legend_title_text="Customer segment")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Segment size")
        counts = df["segment"].value_counts().rename_axis("segment").reset_index(name="customers")
        fig2 = px.pie(counts, values="customers", names="segment", hole=.55,
                      color_discrete_sequence=px.colors.qualitative.Bold,
                      template=PLOTLY_TEMPLATE)
        fig2.update_layout(height=480, legend_title_text="")
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Segment profile")
    profile = df.groupby(["cluster", "segment"], as_index=False).agg(
        customers=("customer_id", "count"),
        avg_income_lakh=("annual_income_lakh", "mean"),
        avg_spending_score=("spending_score", "mean"),
        avg_age=("age", "mean"),
        avg_visits_per_month=("visits_per_month", "mean")
    ).round(1)
    st.dataframe(profile, use_container_width=True, hide_index=True)

with tab_clusters:
    st.subheader("Explore cluster characteristics")
    selected = st.selectbox("Choose a segment", sorted(df["segment"].unique()))
    segment_df = df[df["segment"] == selected]
    a, b, c = st.columns(3)
    a.metric("Customers", len(segment_df))
    b.metric("Average income", f"₹{segment_df['annual_income_lakh'].mean():.1f} lakh")
    c.metric("Average spending score", f"{segment_df['spending_score'].mean():.1f}")
    col1, col2 = st.columns(2)
    with col1:
        gender_counts = segment_df["gender"].value_counts().rename_axis("gender").reset_index(name="customers")
        st.plotly_chart(px.bar(gender_counts, x="gender", y="customers", title="Gender distribution",
                               template=PLOTLY_TEMPLATE, color="gender"), use_container_width=True)
    with col2:
        city_counts = segment_df["city"].value_counts().head(10).rename_axis("city").reset_index(name="customers")
        st.plotly_chart(px.bar(city_counts, x="city", y="customers", title="Top cities",
                               template=PLOTLY_TEMPLATE, color="city"), use_container_width=True)
    st.markdown("**Customers in selected segment**")
    st.dataframe(segment_df[["customer_id", "gender", "age", "city", "annual_income_lakh",
                             "spending_score", "visits_per_month"]].reset_index(drop=True),
                 use_container_width=True, hide_index=True)

with tab_elbow:
    st.subheader("Elbow method")
    st.write("Compare inertia across different values of K. Look for the point where the decrease begins to slow.")
    k_values = list(range(1, 11))
    inertias = []
    for value in k_values:
        trial = KMeans(n_clusters=value, random_state=int(random_state), n_init=int(n_init))
        trial.fit(X_scaled)
        inertias.append(trial.inertia_)
    elbow_fig = px.line(x=k_values, y=inertias, markers=True,
                        labels={"x": "Number of clusters (K)", "y": "Inertia"},
                        title="Elbow curve", template=PLOTLY_TEMPLATE)
    elbow_fig.update_layout(height=440)
    st.plotly_chart(elbow_fig, use_container_width=True)
    st.info(f"Current model is using K = {k}. Use the curve as a guide; the best K is not selected automatically.")

with tab_data:
    st.subheader("Dataset preview")
    st.caption(f"Showing {len(df):,} cleaned rows and {len(df.columns)} columns.")
    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download clustered dataset",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="customer_segments_clustered.csv",
        mime="text/csv",
        use_container_width=True
    )

with tab_predict:
    st.subheader("Assign a segment to a new customer")
    st.write("Enter annual income and spending score. The trained K-Means model will find the nearest cluster.")
    p1, p2 = st.columns(2)
    with p1:
        income = st.number_input("Annual income (₹ lakh)", min_value=0.0, max_value=1000.0, value=22.0, step=0.5)
    with p2:
        spending = st.slider("Spending score", min_value=1, max_value=100, value=85)
    if st.button("Predict customer segment", type="primary"):
        new_scaled = scaler.transform(pd.DataFrame({
            "annual_income_lakh": [income],
            "spending_score": [spending]
        }))
        cluster_id = int(model.predict(new_scaled)[0])
        segment = segment_names.get(cluster_id, f"Cluster {cluster_id}")
        st.success(f"Predicted segment: **{segment}** (Cluster {cluster_id})")

st.markdown("---")
st.caption("K-Means Customer Segmentation • Unsupervised Learning")
