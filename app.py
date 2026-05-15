import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import os

from src.data_processing import preprocess_pipeline
from src.segmentation import perform_clustering, get_cluster_profiles
from src.predictive_models import train_churn_models, predict_future_spending
from src.explainability import generate_shap_values, plot_shap_summary, get_feature_importance
from src.recommendation import build_product_recommendation_model, get_recommendations, cross_selling_opportunities
from src.strategy_generator import generate_business_strategies

st.set_page_config(page_title="Customer Intelligence Platform", layout="wide", page_icon="📊")

# --- Custom CSS for Styling ---
st.markdown("""
<style>
    .reportview-container {
        background: #0E1117;
    }
    .main {
        background: #0E1117;
        color: #FFFFFF;
    }
    .stMetric {
        background-color: #1E2127;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #333;
    }
    h1, h2, h3 {
        color: #00E5FF;
        font-family: 'Inter', sans-serif;
    }
    .strategy-card {
        background-color: #1A1D24;
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        border-left: 5px solid #00E5FF;
    }
    .strategy-card h4 {
        color: #00E5FF;
    }
</style>
""", unsafe_allow_html=True)

# --- Data Loading ---
@st.cache_data
def load_and_process_data():
    filepath = 'data/ecommerce_data.csv'
    if not os.path.exists(filepath):
        return None, None, None, None
    return preprocess_pipeline(filepath)

# --- Main App ---
st.title("🚀 Advanced Customer Intelligence Platform")
st.markdown("Unlock deep insights, predict behavior, and personalize experiences.")

raw_data, customer_data, scaled_data, scaler = load_and_process_data()

if raw_data is None:
    st.error("Data not found. Please ensure `data/ecommerce_data.csv` is generated.")
    st.stop()

# --- Navigation ---
tabs = st.tabs([
    "📈 Overview & KPIs", 
    "🧩 Segmentation", 
    "🔮 Predictive Analytics", 
    "🛍️ Recommendations",
    "💼 Business Strategy"
])

# --- 1. Overview & KPIs ---
with tabs[0]:
    st.header("Business Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Customers", f"{len(customer_data):,}")
    col2.metric("Total Revenue", f"${customer_data['Monetary'].sum():,.2f}")
    col3.metric("Avg Order Value", f"${customer_data['Avg_Order_Value'].mean():,.2f}")
    col4.metric("Avg CLV", f"${customer_data['CLV'].mean():,.2f}")
    
    st.markdown("---")
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Revenue by Category")
        cat_rev = raw_data.groupby('Product_Category')['Total_Amount'].sum().reset_index()
        fig = px.pie(cat_rev, values='Total_Amount', names='Product_Category', hole=0.4, 
                     color_discrete_sequence=px.colors.sequential.Teal)
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.subheader("Purchase Frequency Distribution")
        fig = px.histogram(customer_data, x="Frequency", nbins=20,
                           color_discrete_sequence=['#00E5FF'])
        st.plotly_chart(fig, use_container_width=True)

# --- 2. Segmentation ---
with tabs[1]:
    st.header("Intelligent Customer Segmentation")
    
    n_clusters = st.slider("Select Number of Segments (K-Means)", min_value=2, max_value=8, value=4)
    
    with st.spinner("Running clustering algorithms..."):
        labels_dict, eval_results = perform_clustering(scaled_data, n_clusters=n_clusters)
        
    st.subheader("Algorithm Comparison")
    eval_df = pd.DataFrame(eval_results).T
    st.dataframe(eval_df.style.background_gradient(cmap='Blues'))
    
    # We will proceed with K-Means for profiling
    labels = labels_dict['KMeans']
    profiles, customer_data_with_clusters = get_cluster_profiles(customer_data, labels, n_clusters)
    
    st.markdown("---")
    st.subheader("Segment Profiles")
    
    # Format profiles for display
    display_profiles = profiles[['Segment_Name', 'Customer_Count', 'Recency', 'Frequency', 'Monetary', 'Avg_Order_Value', 'CLV']].copy()
    display_profiles = display_profiles.round(2)
    st.dataframe(display_profiles)
    
    # 3D Scatter for Segmentation
    st.markdown("---")
    st.subheader("Customer Landscape (3D Visualization)")
    
    fig = px.scatter_3d(customer_data_with_clusters, x='Recency', y='Frequency', z='Monetary',
              color='Cluster', opacity=0.7, size='CLV', 
              color_continuous_scale=px.colors.sequential.Viridis,
              hover_data=['Segment_Name', 'Customer_ID'])
    fig.update_layout(margin=dict(l=0, r=0, b=0, t=0))
    st.plotly_chart(fig, use_container_width=True)

# --- 3. Predictive Analytics ---
with tabs[2]:
    st.header("Predictive Intelligence")
    
    features = ['Recency', 'Frequency', 'Monetary', 'Avg_Order_Value', 'Age', 'Interaction_Score', 'Support_Calls']
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Churn Prediction Model")
        with st.spinner("Training churn models..."):
            best_model, best_name, churn_results, X_test, y_test = train_churn_models(customer_data, features)
            
        st.success(f"Best Model: **{best_name}**")
        res_df = pd.DataFrame(churn_results).T[['ROC_AUC', 'F1-Score', 'Accuracy']]
        st.dataframe(res_df.style.background_gradient(cmap='viridis'))
        
        st.markdown("##### Feature Importance for Churn")
        importance = get_feature_importance(best_model, features, best_name)
        if not importance.empty:
            fig = px.bar(importance, x='Importance', y='Feature', orientation='h', color='Importance', color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Future CLV Forecasting")
        with st.spinner("Training CLV model..."):
            clv_model, rmse, r2 = predict_future_spending(customer_data, features)
        
        st.metric("Model R² Score", f"{r2:.3f}")
        st.metric("Root Mean Squared Error", f"${rmse:.2f}")
        
        # Explainability
        st.markdown("##### Explainable AI (SHAP)")
        if st.button("Generate SHAP Summary Plot"):
            with st.spinner("Calculating SHAP values..."):
                explainer, shap_values = generate_shap_values(best_model, customer_data[features], X_test, best_name)
                fig = plot_shap_summary(explainer, shap_values, X_test)
                st.pyplot(fig)
                st.info("SHAP values explain how much each feature contributes to the prediction of churn.")

# --- 4. Recommendations ---
with tabs[3]:
    st.header("Personalized Recommendations")
    
    with st.spinner("Building Recommendation Engine..."):
        item_correlation = build_product_recommendation_model(raw_data)
        
    st.subheader("Customer Product Recommender")
    cust_id = st.selectbox("Select Customer ID", customer_data['Customer_ID'].head(100).tolist())
    
    recs = get_recommendations(cust_id, raw_data, item_correlation, top_n=3)
    
    st.write(f"Top suggested categories for **{cust_id}**:")
    cols = st.columns(3)
    for i, rec in enumerate(recs):
        with cols[i]:
            st.info(f"🛒 {rec}")
            
    st.markdown("---")
    st.subheader("Segment Cross-Selling Strategy")
    # Make sure we have profiles from Tab 2
    if 'profiles' not in locals():
        # Fallback if tab 2 wasn't run
        labels_dict, _ = perform_clustering(scaled_data, n_clusters=4)
        profiles, _ = get_cluster_profiles(customer_data, labels_dict['KMeans'], 4)
        
    strategies = cross_selling_opportunities(profiles)
    for seg, strat in strategies.items():
        st.markdown(f"- **{seg}**: {strat}")

# --- 5. Business Strategy ---
with tabs[4]:
    st.header("Automated Business Strategy Generator")
    st.markdown("AI-driven actionable insights based on segment behavior.")
    
    if 'profiles' not in locals():
        labels_dict, _ = perform_clustering(scaled_data, n_clusters=4)
        profiles, _ = get_cluster_profiles(customer_data, labels_dict['KMeans'], 4)
        
    biz_strategies = generate_business_strategies(profiles)
    
    for strategy in biz_strategies:
        st.markdown(f"<div class='strategy-card'>{strategy}</div>", unsafe_allow_html=True)
