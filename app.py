import streamlit as st
import pandas as pd   
import plotly.express as px

st.set_page_config(
    page_title="Buyer Segmentation Dashboard",
    page_icon="🏠",
    layout="wide"
)

# ==========================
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

    st.write(
    """
    **Project Title**

    Real Estate Buyer Segmentation
    and Investment Profiling


    **Objective**

    Identify different buyer groups
    using Machine Learning clustering
    techniques.


    **Dataset**

    10,000 Real Estate Buyer Records
    """
    )


# ML Methodology
with st.sidebar.expander("⚙️ ML Methodology"):

    st.write(
    """
    **Machine Learning Workflow**

    1. Data Collection
    - Real estate buyer dataset


    2. Data Preprocessing
    - Data cleaning
    - Encoding categorical variables
    - Feature scaling


    3. Machine Learning Models
    - K-Means Clustering
    - Hierarchical Clustering


    4. Analysis
    - Buyer segmentation
    - Investment profiling
    - Business insights


    5. Dashboard
    - Interactive visualization using Streamlit
    """
    )


# Technologies
with st.sidebar.expander("🛠️ Technologies Used"):

    st.write(
    """
    **Programming Language**
    - Python


    **Libraries**
    - Pandas
    - NumPy
    - Scikit-learn
    - Plotly


    **Dashboard**
    - Streamlit
    """
    )


# Model Information
with st.sidebar.expander("📊 Model Information"):

    st.write(
    """
    **Algorithms Used**

    • K-Means Clustering

    • Hierarchical Clustering


    **Features Used**

    • Age

    • Floor Area

    • Satisfaction Score

    • Buyer Behaviour
    """
    )


# Business Insights
with st.sidebar.expander("💡 Business Insights"):

    st.write(
    """
    This dashboard helps businesses:

    ✓ Understand buyer behavior

    ✓ Identify investment customers

    ✓ Improve marketing strategies

    ✓ Create customer segments
    """
    )


# Developer Information
with st.sidebar.expander("👩‍💻 Developer"):

    st.write(
    """
    Developed By:

    Ishwari Thakare

    Computer Engineering Student


    Skills:

    Python

    Machine Learning

    Data Analysis

    Streamlit
    """
    )



st.sidebar.title("Dashboard Filters")
st.sidebar.write("Explore different buyer segments")

st.write(
    """
    This dashboard provides insights into real estate buyer segments
    using Machine Learning clustering techniques.
    """
)

# Dataset Upload
st.header("Upload Buyer Dataset")

uploaded_file = st.file_uploader(
    "Upload your CSV file",
    type=["csv"]
)

if uploaded_file is not None:
    
    # Read dataset
    df = pd.read_csv(uploaded_file) 

        # KPI Metrics
    st.subheader("Project Overview")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
     st.metric(
        "👥 Total Buyers",
        df.shape[0]
    )

    with col2:
     st.metric(
        "🎯 Buyer Segments",
        df["Cluster"].nunique()
    )

    with col3:
     st.metric(
        "⭐ Avg Satisfaction",
        round(df["satisfaction_score"].mean(),2)
    )

    with col4:
     st.metric(
        "🏠 Avg Area (sqft)",
        round(df["floor_area_sqft"].mean(),2)
    )

    st.success("Dataset uploaded successfully!")

    # Display dataset
    st.subheader("Dataset Preview")
    st.dataframe(df.head())  
    st.divider()
    st.subheader("Dataset Columns")
    st.write(df.columns.tolist()) 
    st.divider()
    # Age Distribution Chart
    st.subheader("Buyer Age Distribution")

    st.bar_chart(df["age"].value_counts().sort_index()) 


# Buyer Segmentation by Cluster
# ==========================   
if uploaded_file is not None:
        st.subheader("📊 Buyer Segmentation by Cluster")
    
           # Count buyers in each cluster
        cluster_count = (
           df["Cluster"]
           .value_counts()
           .sort_index()
           .reset_index()
        )
    
    cluster_count.columns = ["Cluster", "Buyers"]
    
    # Convert Cluster to text so Plotly treats it as categories
    cluster_count["Cluster"] = cluster_count["Cluster"].astype(str)
    
    fig = px.bar(
        cluster_count,
        x="Cluster",
        y="Buyers",
        color="Cluster",
        text="Buyers",
        title="Buyer Distribution Across Clusters",
        color_discrete_sequence=px.colors.qualitative.Set2
     )
    
    fig.update_traces(
           textposition="outside",
           textfont_size=14
    )
    
    fig.update_layout(
        xaxis_title="Buyer Cluster",
        yaxis_title="Number of Buyers",
        title_x=0.25,
        showlegend=False,
        template="plotly_white"
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
        # Cluster Profile Analysis
    st.subheader("Cluster Profile Analysis")
    
    cluster_profile = df.groupby("Cluster")[["age", "floor_area_sqft", "satisfaction_score"]].mean()
    
    st.dataframe(cluster_profile) 
    
        # Cluster Filter
    st.subheader("Explore Individual Buyer Segment")
    
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 Filter Buyers")
    
    selected_cluster = st.sidebar.multiselect(
          "Buyer Cluster",
           sorted(df["Cluster"].unique()),
           default=sorted(df["Cluster"].unique())
    )
    
    selected_gender = st.sidebar.multiselect(
           "Gender",
           sorted(df["gender"].unique()),
           default=sorted(df["gender"].unique())
        )
    
    selected_country = st.sidebar.multiselect(
           "Country",
           sorted(df["country"].unique()),
           default=sorted(df["country"].unique())
        )
    
    selected_loan = st.sidebar.multiselect( 
       
          "Loan Applied",
           sorted(df["loan_applied"].unique()),
           default=sorted(df["loan_applied"].unique())
        )
    
    filtered_data = df[
        (df["Cluster"].isin(selected_cluster)) &
        (df["gender"].isin(selected_gender)) &
        (df["country"].isin(selected_country)) &
        (df["loan_applied"].isin(selected_loan))
    ]
    
    st.info(f"📊 Filtered Buyers: {filtered_data.shape[0]}")
    
    st.dataframe(filtered_data.head(20))  
    
        # Download Filtered Data
    
    st.subheader("Download Cluster Data")
    
    csv = filtered_data.to_csv(index=False)
    
    st.download_button(
        label="Download Selected Cluster Data",
        data=csv,
        file_name=f"Cluster_{selected_cluster}_buyers.csv",
        mime="text/csv"
    )
        # Acquisition Purpose Analysis
    st.subheader("Buyer Purpose Distribution")
    
    purpose_count = filtered_data["acquisition_purpose"].value_counts()
    
    st.bar_chart(purpose_count) 
    
         # Satisfaction Score Analysis
    st.subheader("Customer Satisfaction Analysis")
    
    satisfaction_count = filtered_data["satisfaction_score"].value_counts().sort_index()
    
    st.bar_chart(satisfaction_count)
         
             
        # Dataset information
    st.subheader("Dataset Shape")
    st.write("Number of Rows:", df.shape[0])
    st.write("Number of Columns:", df.shape[1])  
    
        # Project Methodology
    
    st.sidebar.markdown("---")
    
    with st.sidebar.expander("📌 Project Methodology"):
    
        st.write(
        """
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
        """
        )
