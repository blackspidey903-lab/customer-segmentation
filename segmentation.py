"""Machine learning logic, kept identical to the project notebook."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

INCOME_OPTIONS = ["Annual Income (k$)", "Annual Income", "annual_income"]
SPENDING_OPTIONS = ["Spending Score (1-100)", "Spending Score", "spending_score"]
PROJECT_K = 5  # chosen in the project from the elbow graph


def prepare_features(df):
    """Select the two features and drop missing rows (no scaling, as in the notebook)."""
    income = next((c for c in INCOME_OPTIONS if c in df.columns), None)
    spending = next((c for c in SPENDING_OPTIONS if c in df.columns), None)
    if income is None or spending is None:
        raise ValueError(
            f"Required columns are missing. The file needs '{INCOME_OPTIONS[0]}' "
            f"and '{SPENDING_OPTIONS[0]}'. Columns found: {', '.join(map(str, df.columns))}.")
    X = df[[income, spending]].dropna().copy()
    if not all(pd.api.types.is_numeric_dtype(X[c]) for c in X) or not np.isfinite(X.to_numpy(float)).all():
        raise ValueError("Income and spending columns must contain only finite numbers.")
    if len(X.drop_duplicates()) < PROJECT_K:
        raise ValueError(f"At least {PROJECT_K} different customers with both values are needed.")
    return X, income, spending


def make_model(k):
    return KMeans(n_clusters=k, n_init=10, random_state=42)


def elbow(X):
    """Inertia (WCSS) for K = 1..10."""
    ks = range(1, min(10, len(X.drop_duplicates())) + 1)
    return pd.DataFrame({"K": list(ks), "Inertia": [make_model(k).fit(X).inertia_ for k in ks]})


def level(value, column):
    """Compare a cluster average with all customers (within half a std = average)."""
    gap = 0.5 * column.std()
    if value > column.mean() + gap:
        return "High"
    if value < column.mean() - gap:
        return "Low"
    return "Average"


def cluster(X, k):
    """Fit K-Means and describe each cluster from its actual averages."""
    model = make_model(k)
    labels = model.fit_predict(X)
    income, spending = X.columns
    rows = []
    for i, (ci, cs) in enumerate(model.cluster_centers_):
        a, b = level(ci, X[income]), level(cs, X[spending])
        name = "Average customers" if a == b == "Average" else f"{a} income, {b.lower()} spending"
        rows.append({"Cluster": i, "Segment": name, "Customers": int((labels == i).sum()),
                     "Avg income": ci, "Avg spending": cs})
    return labels, pd.DataFrame(rows), model.inertia_
