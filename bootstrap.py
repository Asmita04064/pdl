import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def bootstrap_eval(model, X, y, n_iterations=100):
    """
    Evaluates a model using bootstrapping with out-of-bag (OOB) samples.
    """
    metrics = {
        "accuracy": [],
        "precision": [],
        "recall": [],
        "f1": []
    }

    n_size = len(X)
    
    # Optional: For convergence plotting, we can return the running scores or just the raw metrics
    
    for _ in range(n_iterations):
        # Sample with replacement
        indices = np.random.choice(range(n_size), n_size, replace=True)
        X_sample = X[indices]
        y_sample = y[indices]

        # Identify Out-of-Bag (OOB) samples
        oob_mask = np.ones(n_size, dtype=bool)
        oob_mask[np.unique(indices)] = False

        X_oob = X[oob_mask]
        y_oob = y[oob_mask]

        # Hande edge cases: no OOB samples, or only one class in OOB
        if len(X_oob) == 0 or len(np.unique(y_oob)) < 2:
            continue

        model.fit(X_sample, y_sample)
        preds = model.predict(X_oob)

        metrics["accuracy"].append(accuracy_score(y_oob, preds))
        metrics["precision"].append(precision_score(y_oob, preds, zero_division=0))
        metrics["recall"].append(recall_score(y_oob, preds, zero_division=0))
        metrics["f1"].append(f1_score(y_oob, preds, zero_division=0))

    return metrics


def compute_ci(scores):
    """
    Computes the 95% Confidence Interval using the percentile method.
    """
    scores = [s for s in scores if not np.isnan(s)]
    if not scores:
        return 0.0, 0.0
    return np.percentile(scores, 2.5), np.percentile(scores, 97.5)