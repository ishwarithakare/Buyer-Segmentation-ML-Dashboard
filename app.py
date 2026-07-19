import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans

st.set_page_config(
    page_title="Buyer Segmentation Dashboard", page_icon="🏠", layout="wide"
)

# Professional Sidebar
# ==========================

st.sidebar.title("🏠 Buyer Segmentation Dashboard")

st.sidebar.markdown("---")

# Filters
st.title("🏠 Machine Learning Based Buyer Segmentation Dashboard")

st.markdown("""
Analyze buyer behavior using **Machine Learning Clustering**.

This dashboard helps identify buyer segments, investment patterns,
customer satisfaction, and business opportunities in the real estate market.
""")

st.markdown("---")


# Project Overview
with st.sidebar.expander("📌 Project Overview"):

    st.write("""
    **Project Title**

    Real Estate Buyer Segmentation
    and Investment Profiling


    **Objective**

    Identify different buyer groups
    using Machine Learning clustering
    techniques.


    **Dataset**

    10,000 Real Estate Buyer Records
    """)


# Technologies
with st.sidebar.expander("🛠️ Technologies Used"):

    st.write("""
    **Programming Language**
    - Python


    **Libraries**
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly


    **Dashboard**
    - Streamlit
    """)


# Model Information
with st.sidebar.expander("📊 Model Information"):

    st.write("""
    **Algorithms Used**

    • K-Means Clustering

    • Hierarchical Clustering (comparative analysis)


    **Features Used**

    • Age

    • Floor Area (sqft)

    • Satisfaction Score
    """)


# Business Insights
with st.sidebar.expander("💡 Business Insights"):

    st.write("""
    This dashboard helps businesses:

    ✓ Understand buyer behavior

    ✓ Identify investment customers

    ✓ Improve marketing strategies

    ✓ Create customer segments
    """)


# Developer Information
with st.sidebar.expander("👩‍💻 Developer"):

    st.write("""
     Developed By:

     Ishwari Thakare

     Computer Engineering Student


     Skills:

     Python

     Machine Learning

     Data Analysis

     Streamlit
     """)


st.sidebar.title("Dashboard Filters")
st.sidebar.write("Explore different buyer segments")

st.write("""
    This dashboard provides insights into real estate buyer segments
    using Machine Learning clustering techniques.
    """)

# ==========================
# Dataset Upload (needed before tabs, since every tab depends on df)
# ==========================
st.header("Upload Buyer Dataset")

uploaded_file = st.file_uploader("Upload Buyer_Segmentation_Result.csv", type=["csv"])


@st.cache_data
def load_data(file):
    return pd.read_csv(file)


if uploaded_file is not None:
    df = load_data(uploaded_file)
else:
    st.warning("Please upload Buyer_Segmentation_Result.csv file")
    st.stop()

# ==========================
# Validate required columns before doing anything else
# ==========================
REQUIRED_COLUMNS = [
    "age",
    "floor_area_sqft",
    "satisfaction_score",
    "gender",
    "country",
    "loan_applied",
    "acquisition_purpose",
]

missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
if missing_cols:
    st.error(
        f"❌ The uploaded file is missing required column(s): {', '.join(missing_cols)}. "
        "Please upload a file matching the Buyer_Segmentation_Result.csv format."
    )
    st.stop()

if df.empty:
    st.error("❌ The uploaded file has no rows. Please upload a non-empty dataset.")
    st.stop()

st.success("Dataset loaded successfully!")

# ==========================
# Clustering configuration: use CSV's pre-computed clusters, or run
# K-Means live in the dashboard (with an elbow-method chart to justify k)
# ==========================
CLUSTER_FEATURES = ["age", "floor_area_sqft", "satisfaction_score"]

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Clustering Configuration")

has_precomputed = "Cluster" in df.columns
cluster_source_options = []
if has_precomputed:
    cluster_source_options.append("Use pre-computed clusters (CSV)")
cluster_source_options.append("Run K-Means live in dashboard")

cluster_source = st.sidebar.radio(
    "Cluster Source",
    cluster_source_options,
    help="Live mode actually fits a K-Means model on the uploaded data inside "
    "this app, rather than just reading a 'Cluster' column from the CSV.",
)


@st.cache_data
def scale_features(data: pd.DataFrame):
    return StandardScaler().fit_transform(data[CLUSTER_FEATURES])


@st.cache_data
def compute_elbow(data: pd.DataFrame, k_range=range(2, 9)):
    X_scaled = scale_features(data)
    inertias = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
    return list(k_range), inertias


@st.cache_data
def run_kmeans(data: pd.DataFrame, k: int):
    X_scaled = scale_features(data)
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    return labels


if cluster_source == "Run K-Means live in dashboard":
    k_values, inertias = compute_elbow(df)

    with st.sidebar.expander("📈 Elbow Method (choosing k)"):
        st.caption(
            "Inertia drops as k increases; pick the k near the 'elbow' where "
            "the drop starts to flatten out."
        )
        elbow_df = pd.DataFrame({"k": k_values, "Inertia": inertias})
        st.line_chart(elbow_df.set_index("k"))

    chosen_k = st.sidebar.slider("Number of Clusters (k)", min_value=2, max_value=8, value=4)
    df["Cluster"] = run_kmeans(df, chosen_k)
    st.sidebar.caption(f"✅ K-Means fit live on {df.shape[0]} records with k={chosen_k}.")
else:
    st.sidebar.caption("Using the 'Cluster' column already present in the uploaded CSV.")

# ==========================
# Auto-generate business-friendly cluster names
# ==========================
# Raw cluster numbers (0, 1, 2...) mean nothing to a client. We rank clusters
# by a composite of floor area + satisfaction (proxy for buyer "value tier")
# and map them to readable segment names automatically, so this works no
# matter how many clusters the model produces.
CLUSTER_LABEL_POOL = [
    "Budget-Conscious Buyers",
    "Value Seekers",
    "Comfort-Oriented Buyers",
    "Premium Buyers",
    "Luxury Investors",
    "Elite Investors",
]


@st.cache_data
def build_cluster_label_map(data: pd.DataFrame) -> dict:
    profile = data.groupby("Cluster")[["floor_area_sqft", "satisfaction_score"]].mean()
    composite_rank = profile.rank().mean(axis=1).sort_values()

    label_map = {}
    for i, cluster_id in enumerate(composite_rank.index):
        if i < len(CLUSTER_LABEL_POOL):
            label_map[cluster_id] = CLUSTER_LABEL_POOL[i]
        else:
            label_map[cluster_id] = f"Segment {cluster_id}"
    return label_map


cluster_label_map = build_cluster_label_map(df)
df["Cluster_Label"] = df["Cluster"].map(cluster_label_map)


def format_cluster(cluster_id):
    return f"{cluster_label_map.get(cluster_id, cluster_id)} (Cluster {cluster_id})"


# ==========================
# PCA projection + silhouette score
# ==========================
# Proves the clustering is actually meaningful: PCA compresses the numeric
# features into 2D so we can visually confirm the clusters are separated,
# and the silhouette score gives a quantitative measure of that separation
# (range -1 to 1; closer to 1 = well-separated, distinct clusters).


@st.cache_data
def compute_pca_and_silhouette(data: pd.DataFrame):
    X_scaled = scale_features(data)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame(coords, columns=["PC1", "PC2"], index=data.index)
    pca_df["Cluster_Label"] = data["Cluster_Label"]

    score = silhouette_score(X_scaled, data["Cluster"])
    explained_var = pca.explained_variance_ratio_.sum()

    return pca_df, score, explained_var


pca_df, silhouette, explained_var = compute_pca_and_silhouette(df)


# ==========================
# Sidebar Filters (defined before tabs so all tabs can use filtered_data)
# ==========================
st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filter Buyers")

selected_cluster = st.sidebar.multiselect(
    "Buyer Cluster",
    sorted(df["Cluster"].unique()),
    default=sorted(df["Cluster"].unique()),
    format_func=format_cluster,
)

selected_gender = st.sidebar.multiselect(
    "Gender", sorted(df["gender"].unique()), default=sorted(df["gender"].unique())
)

selected_country = st.sidebar.multiselect(
    "Country", sorted(df["country"].unique()), default=sorted(df["country"].unique())
)

selected_loan = st.sidebar.multiselect(
    "Loan Applied",
    sorted(df["loan_applied"].unique()),
    default=sorted(df["loan_applied"].unique()),
)

filtered_data = df[
    (df["Cluster"].isin(selected_cluster))
    & (df["gender"].isin(selected_gender))
    & (df["country"].isin(selected_country))
    & (df["loan_applied"].isin(selected_loan))
]

# ==========================
# Tabs
# ==========================
tab1, tab2, tab3, tab4 = st.tabs(
    ["🏠 Overview", "📊 Analytics", "👥 Segmentation", "💡 Business Insights"]
)

# ---- TAB 1: Overview ----
with tab1:
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("👥 Total Buyers", df.shape[0])

    with col2:
        st.metric("🎯 Buyer Segments", df["Cluster"].nunique())

    with col3:
        st.metric("⭐ Avg Satisfaction", round(df["satisfaction_score"].mean(), 2))

    with col4:
        st.metric("🏠 Avg Area (sqft)", round(df["floor_area_sqft"].mean(), 2))

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.divider()
    st.subheader("Dataset Columns")
    st.write(df.columns.tolist())

    st.divider()
    st.subheader("Dataset Shape")
    st.write("Number of Rows:", df.shape[0])
    st.write("Number of Columns:", df.shape[1])

# ---- TAB 2: Analytics ----
with tab2:
    st.subheader("Buyer Age Distribution")
    age_counts = df["age"].value_counts().sort_index().reset_index()
    age_counts.columns = ["Age", "Buyers"]
    fig_age = px.bar(
        age_counts, x="Age", y="Buyers", title="Buyers by Age",
        color_discrete_sequence=["#2E86AB"],
    )
    fig_age.update_layout(template="plotly_white", title_x=0.25, showlegend=False)
    st.plotly_chart(fig_age, use_container_width=True)

    st.subheader("Customer Satisfaction Analysis")
    satisfaction_count = (
        filtered_data["satisfaction_score"].value_counts().sort_index().reset_index()
    )
    satisfaction_count.columns = ["Satisfaction Score", "Buyers"]
    fig_sat = px.bar(
        satisfaction_count, x="Satisfaction Score", y="Buyers",
        title="Buyers by Satisfaction Score",
        color_discrete_sequence=["#A23B72"],
    )
    fig_sat.update_layout(template="plotly_white", title_x=0.25, showlegend=False)
    st.plotly_chart(fig_sat, use_container_width=True)

    st.subheader("Buyer Purpose Distribution")
    purpose_count = filtered_data["acquisition_purpose"].value_counts().reset_index()
    purpose_count.columns = ["Purpose", "Buyers"]
    fig_purpose = px.bar(
        purpose_count, x="Purpose", y="Buyers",
        title="Buyers by Acquisition Purpose",
        color_discrete_sequence=["#F18F01"],
    )
    fig_purpose.update_layout(template="plotly_white", title_x=0.25, showlegend=False)
    st.plotly_chart(fig_purpose, use_container_width=True)

# ---- TAB 3: Segmentation ----
with tab3:
    st.subheader("📊 Buyer Segmentation by Cluster")

    cluster_count = df["Cluster_Label"].value_counts().reset_index()
    cluster_count.columns = ["Segment", "Buyers"]

    fig = px.bar(
        cluster_count,
        x="Segment",
        y="Buyers",
        color="Segment",
        text="Buyers",
        title="Buyer Distribution Across Segments",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )

    fig.update_traces(textposition="outside", textfont_size=14)

    fig.update_layout(
        xaxis_title="Buyer Segment",
        yaxis_title="Number of Buyers",
        title_x=0.25,
        showlegend=False,
        template="plotly_white",
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cluster Profile Analysis")
    cluster_profile = df.groupby("Cluster_Label")[
        ["age", "floor_area_sqft", "satisfaction_score"]
    ].mean().round(2)
    cluster_profile.index.name = "Segment"
    st.dataframe(cluster_profile)

    st.caption(
        "Segment names are auto-derived from each cluster's average floor area "
        "and satisfaction score (higher on both → higher-value segment name)."
    )

    st.divider()
    st.subheader("🔬 Cluster Validity: PCA Projection")

    score_col1, score_col2 = st.columns(2)
    with score_col1:
        st.metric("Silhouette Score", f"{silhouette:.3f}", help="Ranges from -1 to 1. "
                   "Above 0.5 indicates strong, well-separated clusters; "
                   "0.25-0.5 is reasonable; below 0.25 suggests overlapping clusters.")
    with score_col2:
        st.metric("Variance Explained by 2D View", f"{explained_var * 100:.1f}%",
                   help="How much of the original feature information is retained "
                   "when compressed to 2 dimensions for this plot.")

    fig_pca = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Cluster_Label",
        title="Buyer Clusters Projected to 2D (PCA)",
        color_discrete_sequence=px.colors.qualitative.Set2,
        opacity=0.7,
    )

    fig_pca.update_layout(
        template="plotly_white",
        title_x=0.25,
        legend_title_text="Buyer Segment",
    )

    st.plotly_chart(fig_pca, use_container_width=True)

    st.subheader("Explore Individual Buyer Segment")
    st.info(f"📊 Filtered Buyers: {filtered_data.shape[0]}")
    st.dataframe(filtered_data.head(20))

# ---- TAB 4: Business Insights ----
with tab4:
    st.subheader("Download Cluster Data")

    csv = filtered_data.to_csv(index=False)
    if selected_cluster:
        cluster_label = "_".join(
            cluster_label_map.get(c, str(c)).replace(" ", "") for c in selected_cluster
        )
    else:
        cluster_label = "none"

    st.download_button(
        label="Download Selected Cluster Data",
        data=csv,
        file_name=f"{cluster_label}_buyers.csv",
        mime="text/csv",
    )

# Project Methodology (sidebar)
st.sidebar.markdown("---")

with st.sidebar.expander("📌 Project Methodology"):

    st.write("""
    **Machine Learning Workflow**

    **1. Data Collection**
    - Real estate buyer dataset

    **2. Data Preprocessing**
    - Data cleaning
    - Encoding categorical variables
    - Feature scaling

    **3. Machine Learning Models**
    - K-Means Clustering
    - Hierarchical Clustering

    **4. Analysis**
    - Buyer segmentation
    - Investment profiling
    - Business insights

    **5. Dashboard**
    - Interactive visualization using Streamlit
    """)
