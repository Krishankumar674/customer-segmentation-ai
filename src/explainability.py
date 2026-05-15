import shap
import pandas as pd
import matplotlib.pyplot as plt

def generate_shap_values(model, X_train, X_test, model_name=""):
    """Generates SHAP values for the given model."""
    
    # Tree based models are supported by TreeExplainer
    if "XGBoost" in model_name or "Random Forest" in model_name:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
        
        return explainer, shap_values
    else:
        # Fallback to KernelExplainer for others (slower)
        explainer = shap.KernelExplainer(model.predict_proba, shap.kmeans(X_train, 10))
        shap_values = explainer.shap_values(X_test)
        
        return explainer, shap_values

def plot_shap_summary(explainer, shap_values, X_test):
    """Returns a SHAP summary plot."""
    # SHAP summary plot doesn't return a figure directly in old versions, 
    # but we can capture the current matplotlib figure.
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    fig = plt.gcf()
    return fig

def get_feature_importance(model, features_list, model_name=""):
    """Gets raw feature importance if available."""
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'Feature': features_list,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False)
        return importance
    elif hasattr(model, 'coef_'):
        importance = pd.DataFrame({
            'Feature': features_list,
            'Importance': abs(model.coef_[0])
        }).sort_values(by='Importance', ascending=False)
        return importance
    else:
        return pd.DataFrame()
