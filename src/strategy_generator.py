import pandas as pd

def generate_business_strategies(segment_profiles):
    """Generates automated business actions for each segment."""
    
    strategies = []
    
    for idx, row in segment_profiles.iterrows():
        segment = row['Segment_Name']
        count = row['Customer_Count']
        recency = row['Recency']
        freq = row['Frequency']
        monetary = row['Monetary']
        
        action_plan = f"**Segment: {segment} ({count} customers)**\n"
        
        if "High-Value" in segment:
            action_plan += "- **Action**: Offer premium membership and VIP exclusive previews.\n"
            action_plan += "- **Communication**: Personalized emails from Account Managers.\n"
            action_plan += f"- **Insight**: They spend on average ${monetary:.2f} and buy {freq:.1f} times.\n"
            
        elif "At-Risk" in segment:
            action_plan += "- **Action**: Send targeted retention campaigns with high-value discount coupons (e.g., 20% off).\n"
            action_plan += "- **Communication**: 'We miss you' emails + SMS alerts.\n"
            action_plan += f"- **Insight**: Haven't purchased in {recency:.0f} days on average. High churn risk.\n"
            
        elif "New" in segment:
            action_plan += "- **Action**: Nurture with onboarding emails, tutorials, and 'first-month' special offers.\n"
            action_plan += "- **Communication**: Educational content about product ecosystem.\n"
            action_plan += f"- **Insight**: Recently joined but low frequency ({freq:.1f}). Need to build habit.\n"
            
        else:
            action_plan += "- **Action**: Increase engagement through loyalty point multipliers and seasonal sales.\n"
            action_plan += "- **Communication**: Standard promotional newsletters.\n"
            action_plan += f"- **Insight**: Steady buyers with average recency ({recency:.0f} days).\n"
            
        strategies.append(action_plan)
        
    return strategies
