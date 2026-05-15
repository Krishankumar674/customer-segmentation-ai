import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

def generate_synthetic_data(num_customers=1000, num_transactions=5000):
    np.random.seed(42)
    random.seed(42)

    # 1. Generate Customers
    customer_ids = [f'CUST_{str(i).zfill(5)}' for i in range(1, num_customers + 1)]
    ages = np.random.normal(loc=35, scale=12, size=num_customers).astype(int)
    ages = np.clip(ages, 18, 80)
    genders = np.random.choice(['Male', 'Female', 'Other'], size=num_customers, p=[0.48, 0.48, 0.04])
    
    # Income simulation with some right skew
    incomes = np.random.lognormal(mean=10.5, sigma=0.5, size=num_customers)
    incomes = np.clip(incomes, 20000, 200000).astype(int)
    
    # Registration dates over the last 2 years
    end_date = datetime(2023, 12, 31)
    start_date = end_date - timedelta(days=730)
    registration_dates = [start_date + timedelta(days=random.randint(0, 730)) for _ in range(num_customers)]
    
    # Engagement and Support
    interaction_scores = np.random.normal(loc=50, scale=20, size=num_customers)
    interaction_scores = np.clip(interaction_scores, 0, 100).astype(int)
    support_calls = np.random.poisson(lam=1.5, size=num_customers)
    
    customers_df = pd.DataFrame({
        'Customer_ID': customer_ids,
        'Age': ages,
        'Gender': genders,
        'Income': incomes,
        'Registration_Date': registration_dates,
        'Interaction_Score': interaction_scores,
        'Support_Calls': support_calls
    })

    # 2. Generate Transactions
    transaction_ids = [f'TXN_{str(i).zfill(6)}' for i in range(1, num_transactions + 1)]
    txn_customer_ids = np.random.choice(customer_ids, size=num_transactions)
    
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Toys']
    product_categories = np.random.choice(categories, size=num_transactions, p=[0.3, 0.25, 0.2, 0.15, 0.1])
    
    # Prices based on category
    base_prices = {'Electronics': 300, 'Clothing': 50, 'Home & Garden': 100, 'Sports': 80, 'Toys': 30}
    product_prices = [np.random.exponential(scale=base_prices[cat]) for cat in product_categories]
    product_prices = np.clip(product_prices, 5, 2000).round(2)
    
    quantities = np.random.poisson(lam=1.2, size=num_transactions)
    quantities = np.clip(quantities, 1, 10)
    
    discounts = np.random.choice([0, 0.1, 0.15, 0.2, 0.5], size=num_transactions, p=[0.6, 0.15, 0.1, 0.1, 0.05])
    
    # Generate transaction dates after registration date of the specific customer
    txn_dates = []
    for cid in txn_customer_ids:
        reg_date = customers_df[customers_df['Customer_ID'] == cid]['Registration_Date'].values[0]
        reg_date = pd.to_datetime(reg_date)
        days_diff = (pd.to_datetime('2023-12-31') - reg_date).days
        if days_diff > 0:
            txn_date = reg_date + timedelta(days=random.randint(0, days_diff))
        else:
            txn_date = reg_date
        txn_dates.append(txn_date)
        
    transactions_df = pd.DataFrame({
        'Transaction_ID': transaction_ids,
        'Customer_ID': txn_customer_ids,
        'Transaction_Date': txn_dates,
        'Product_Category': product_categories,
        'Product_Price': product_prices,
        'Quantity': quantities,
        'Discount_Applied': discounts
    })
    
    # Calculate Total Amount
    transactions_df['Total_Amount'] = (transactions_df['Product_Price'] * transactions_df['Quantity'] * (1 - transactions_df['Discount_Applied'])).round(2)

    # 3. Add Churn target (for predictive modeling)
    # Let's say churn is higher if interaction is low, support calls are high, and recency is high
    
    # Merge for calculating churn
    merged_for_churn = transactions_df.groupby('Customer_ID').agg({'Transaction_Date': 'max'}).reset_index()
    merged_for_churn.rename(columns={'Transaction_Date': 'Last_Purchase_Date'}, inplace=True)
    customers_df = pd.merge(customers_df, merged_for_churn, on='Customer_ID', how='left')
    
    # Fill missing last purchase date with registration date
    customers_df['Last_Purchase_Date'] = customers_df['Last_Purchase_Date'].fillna(customers_df['Registration_Date'])
    
    customers_df['Days_Since_Last_Purchase'] = (pd.to_datetime('2023-12-31') - pd.to_datetime(customers_df['Last_Purchase_Date'])).dt.days
    
    # Churn probability
    churn_prob = (
        (customers_df['Days_Since_Last_Purchase'] > 180).astype(int) * 0.4 + 
        (customers_df['Support_Calls'] > 3).astype(int) * 0.3 + 
        (customers_df['Interaction_Score'] < 30).astype(int) * 0.3
    )
    
    # Add random noise
    churn_prob = churn_prob + np.random.normal(0, 0.1, size=len(customers_df))
    customers_df['Churn'] = (churn_prob > 0.5).astype(int)

    # Clean up intermediate columns
    customers_df.drop(columns=['Last_Purchase_Date', 'Days_Since_Last_Purchase'], inplace=True)

    # Merge into a single dataset
    final_df = pd.merge(transactions_df, customers_df, on='Customer_ID', how='left')
    
    # Create directory if it doesn't exist
    os.makedirs('data', exist_ok=True)
    
    # Save to CSV
    final_df.to_csv('data/ecommerce_data.csv', index=False)
    print("Dataset generated and saved to data/ecommerce_data.csv")
    
    return final_df

if __name__ == "__main__":
    generate_synthetic_data(num_customers=2000, num_transactions=15000)
