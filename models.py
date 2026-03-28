from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def get_model(name):
    """Returns a single scikit-learn model."""
    if name == "Logistic Regression":
        return LogisticRegression(max_iter=2000, random_state=42)
    elif name == "Decision Tree":
        return DecisionTreeClassifier(random_state=42)
    elif name == "Random Forest":
        return RandomForestClassifier(n_estimators=100, random_state=42)
    return None

def get_all_models():
    """Returns a dictionary of all supported models for comparison mode."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }