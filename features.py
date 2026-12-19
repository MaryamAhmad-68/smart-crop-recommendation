"""Custom transformer (kept in its own file so joblib can reload the model anywhere)."""
from sklearn.base import BaseEstimator, TransformerMixin


class AddFeatures(BaseEstimator, TransformerMixin):
    """Adds two engineered soil features: total NPK and the N-to-K ratio."""

    def fit(self, X, y=None):
        return self  # nothing to learn

    def transform(self, X):
        X = X.copy()
        X["npk_sum"] = X["N"] + X["P"] + X["K"]
        X["n_to_k"] = X["N"] / (X["K"] + 1)  # +1 avoids division by zero
        return X