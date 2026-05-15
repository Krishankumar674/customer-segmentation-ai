import pandas as pd
import numpy as np

def build_product_recommendation_model(transactions_df):
    """Builds a simple item-item collaborative filtering model based on co-occurrence."""
    
    # Create a user-item matrix (using Quantity or just 1 for purchase)
    # We will use whether a user bought an item or not (implicit feedback)
    user_item = pd.pivot_table(
        transactions_df, 
        index='Customer_ID', 
        columns='Product_Category', 
        values='Quantity', 
        aggfunc='sum',
        fill_value=0
    )
    
    # Binarize it
    user_item_bin = (user_item > 0).astype(int)
    
    # Item-item co-occurrence matrix
    item_cooccurrence = user_item_bin.T.dot(user_item_bin)
    
    # Normalize by total occurrences to get probabilities
    item_totals = np.diag(item_cooccurrence)
    item_correlation = item_cooccurrence / item_totals[:, np.newaxis]
    
    # Set diagonal to 0
    np.fill_diagonal(item_correlation.values, 0)
    
    return item_correlation

def get_recommendations(customer_id, transactions_df, item_correlation_matrix, top_n=2):
    """Gets top N product category recommendations for a specific customer."""
    
    # Get what the user has already bought
    user_purchases = transactions_df[transactions_df['Customer_ID'] == customer_id]['Product_Category'].unique()
    
    if len(user_purchases) == 0:
        # Fallback to most popular categories
        popular = transactions_df['Product_Category'].value_counts().head(top_n).index.tolist()
        return popular
        
    scores = {}
    for item in item_correlation_matrix.columns:
        if item not in user_purchases:
            # Score is the sum of correlations with already purchased items
            score = 0
            for purchased_item in user_purchases:
                if purchased_item in item_correlation_matrix.index:
                    score += item_correlation_matrix.loc[purchased_item, item]
            scores[item] = score
            
    # Sort and return top N
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [item[0] for item in sorted_items[:top_n]]

def cross_selling_opportunities(segment_profiles):
    """Recommends cross-selling strategies based on segment."""
    strategies = {}
    
    for idx, row in segment_profiles.iterrows():
        segment = row['Segment_Name']
        if "High-Value" in segment:
            strategies[segment] = "Upsell Premium Subscriptions & Exclusive Products"
        elif "At-Risk" in segment:
            strategies[segment] = "Cross-sell Discounted Bundles & Essentials"
        elif "New" in segment:
            strategies[segment] = "Cross-sell Popular Starter Kits"
        else:
            strategies[segment] = "Cross-sell Seasonal Offers"
            
    return strategies
