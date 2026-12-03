import os
import subprocess
import sys
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted


project_dir = Path(__file__).resolve().parent
preprocess_path = project_dir / "preprocess.py"
artifact_path = project_dir / "scamshield_model.joblib"

# Ask preprocess.py to fit and export only the selected LinearSVC and its transformers.
export_environment = os.environ.copy()
export_environment["SCAMSHIELD_EXPORT_SELECTED_MODEL"] = "1"
subprocess.run(
    [sys.executable, str(preprocess_path)],
    cwd=project_dir,
    env=export_environment,
    check=True,
)

# Load the artifact to verify it contains fitted objects with consistent feature order.
model_artifact = joblib.load(artifact_path)
linear_svc = model_artifact["linear_svc"]
tfidf_vectorizer = model_artifact["tfidf_vectorizer"]
one_hot_encoder = model_artifact["one_hot_encoder"]
preprocessing_config = model_artifact["preprocessing_config"]

if not isinstance(linear_svc, LinearSVC):
    raise TypeError("The saved classifier is not a LinearSVC model.")
if not isinstance(tfidf_vectorizer, TfidfVectorizer):
    raise TypeError("The saved TF-IDF object is not a TfidfVectorizer.")
if not isinstance(one_hot_encoder, OneHotEncoder):
    raise TypeError("The saved categorical encoder is not a OneHotEncoder.")

check_is_fitted(linear_svc)
check_is_fitted(tfidf_vectorizer)
check_is_fitted(one_hot_encoder)

if linear_svc.n_features_in_ != preprocessing_config["feature_count"]:
    raise ValueError(
        "Saved LinearSVC feature count does not match the preprocessing config."
    )

print(f"Loaded and verified Joblib artifact: {artifact_path}")
print(f"LinearSVC expects {linear_svc.n_features_in_} features.")
