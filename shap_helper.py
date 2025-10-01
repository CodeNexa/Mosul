"""SHAP explainability helper for Mosul prototype.
This module attempts to use shap if available. If shap is not installed,
it falls back to a simple permutation-importance style explanation.
The model expected is a callable that takes a numpy array (n_samples, n_features)
and returns anomaly scores (n_samples,).
"""
import numpy as np

def explain_with_shap(model_fn, X, nsamples=100):
    try:
        import shap
        explainer = shap.KernelExplainer(model_fn, X[:50])
        shap_values = explainer.shap_values(X, nsamples=nsamples)
        return {'method':'shap','shap_values':shap_values}
    except Exception as e:
        # fallback permutation importance
        baseline = model_fn(X).copy()
        n_features = X.shape[1]
        import copy
        imps = np.zeros(n_features)
        for j in range(n_features):
            Xp = X.copy()
            np.random.shuffle(Xp[:, j])
            pred = model_fn(Xp)
            # importance = change in mean absolute score
            imps[j] = float(np.mean(np.abs(pred - baseline)))
        return {'method':'permutation','importances':imps.tolist()}

if __name__ == '__main__':
    print('shap_helper module loaded')
