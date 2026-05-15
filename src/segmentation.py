import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score

def find_optimal_k(df_scaled, max_k=10):
    """Finds optimal K using Elbow method."""
    inertias = []
    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(df_scaled)
        inertias.append(kmeans.inertia_)
    return inertias

def perform_clustering(df_scaled, n_clusters=4):
    """Runs multiple clustering algorithms and compares them."""
    
    results = {}
    labels_dict = {}
    
    # 1. K-Means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels_dict['KMeans'] = kmeans.fit_predict(df_scaled)
    
    # 2. Hierarchical Clustering
    hc = AgglomerativeClustering(n_clusters=n_clusters)
    labels_dict['Hierarchical'] = hc.fit_predict(df_scaled)
    
    # 3. Gaussian Mixture Models
    gmm = GaussianMixture(n_components=n_clusters, random_state=42)
    labels_dict['GMM'] = gmm.fit_predict(df_scaled)
    
    # Evaluate models
    for name, labels in labels_dict.items():
        if len(np.unique(labels)) > 1:
            sil_score = silhouette_score(df_scaled, labels)
            db_score = davies_bouldin_score(df_scaled, labels)
            results[name] = {'Silhouette': sil_score, 'Davies_Bouldin': db_score}
            
    # DBSCAN (not forcing n_clusters)
    dbscan = DBSCAN(eps=1.5, min_samples=5)
    db_labels = dbscan.fit_predict(df_scaled)
    if len(np.unique(db_labels)) > 1:
        labels_dict['DBSCAN'] = db_labels
        results['DBSCAN'] = {
            'Silhouette': silhouette_score(df_scaled, db_labels),
            'Davies_Bouldin': davies_bouldin_score(df_scaled, db_labels)
        }
        
    return labels_dict, results

def get_cluster_profiles(customer_data, labels, n_clusters):
    """Analyzes characteristics of each cluster."""
    customer_data = customer_data.copy()
    customer_data['Cluster'] = labels
    
    # Calculate means for each numeric feature by cluster
    profiles = customer_data.groupby('Cluster').mean(numeric_only=True).reset_index()
    
    # Count of customers in each cluster
    counts = customer_data['Cluster'].value_counts().sort_index()
    profiles['Customer_Count'] = counts.values
    
    # Assign names to segments based on RFM heuristics
    segment_names = []
    for i in range(n_clusters):
        row = profiles[profiles['Cluster'] == i]
        recency = row['Recency'].values[0]
        frequency = row['Frequency'].values[0]
        monetary = row['Monetary'].values[0]
        
        if monetary > profiles['Monetary'].mean() and frequency > profiles['Frequency'].mean():
            segment_names.append("High-Value Loyal")
        elif recency > profiles['Recency'].mean() and frequency < profiles['Frequency'].mean():
            segment_names.append("At-Risk / Churning")
        elif recency < profiles['Recency'].mean() and frequency < profiles['Frequency'].mean():
            segment_names.append("New Customers")
        else:
            segment_names.append("Average Customers")
            
    profiles['Segment_Name'] = segment_names
    
    # Map Segment_Name to the customer level data
    segment_map = dict(zip(profiles['Cluster'], profiles['Segment_Name']))
    customer_data['Segment_Name'] = customer_data['Cluster'].map(segment_map)
    
    return profiles, customer_data
