import json
import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request
from scipy.sparse import csr_matrix, hstack


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = PROJECT_DIR / "scamshield_model.joblib"
DATABASE_PATH = PROJECT_DIR / "scamshield.db"

# Load the fitted classifier and preprocessing objects once when the app starts.
artifact = joblib.load(ARTIFACT_PATH)
model = artifact["linear_svc"]
tfidf_vectorizer = artifact["tfidf_vectorizer"]
one_hot_encoder = artifact["one_hot_encoder"]
preprocessing_config = artifact["preprocessing_config"]

TEXT_COLUMNS = preprocessing_config["text_columns"]
CATEGORICAL_COLUMNS = preprocessing_config["categorical_columns"]
BINARY_COLUMNS = preprocessing_config["binary_columns"]
FEATURE_COUNT = preprocessing_config["feature_count"]
FEATURE_BLOCK_ORDER = preprocessing_config["feature_block_order"]

if FEATURE_BLOCK_ORDER != [
    "tfidf_text",
    "one_hot_categorical",
    "binary_numeric",
]:
    raise RuntimeError("The saved model uses an unsupported feature block order.")

if TEXT_COLUMNS[0] != "title":
    raise RuntimeError("The saved text-column order does not begin with 'title'.")

feature_names = (
    tfidf_vectorizer.get_feature_names_out().tolist()
    + one_hot_encoder.get_feature_names_out(CATEGORICAL_COLUMNS).tolist()
    + BINARY_COLUMNS
)
if (
    len(feature_names) != FEATURE_COUNT
    or feature_names != preprocessing_config["feature_names"]
    or model.n_features_in_ != FEATURE_COUNT
):
    raise RuntimeError("Saved model and preprocessing feature ordering do not match.")

TEXT_JOIN_SEPARATOR = preprocessing_config["text_join_separator"]
TEXT_MISSING_VALUE = preprocessing_config["text_missing_value"]
CATEGORICAL_MISSING_VALUE = preprocessing_config["categorical_missing_value"]

FIELD_LABELS = {
    "title": "Job title",
    "location": "Location",
    "department": "Department",
    "salary_range": "Salary range",
    "company_profile": "Company profile",
    "description": "Job description",
    "requirements": "Requirements",
    "benefits": "Benefits",
    "telecommuting": "Telecommuting",
    "has_company_logo": "Company logo",
    "has_questions": "Screening questions",
    "employment_type": "Employment type",
    "required_experience": "Required experience",
    "required_education": "Required education",
    "industry": "Industry",
    "function": "Job function",
}

app = Flask(__name__)


def initialize_database():
    """Create the prediction history table when the application starts."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS prediction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_title TEXT,
                    submitted_data TEXT,
                    prediction TEXT,
                    created_at TIMESTAMP
                )
                """
            )


def save_prediction(job_title, submitted_data, prediction):
    """Store a prediction and its submitted form data using bound SQL parameters."""
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        with connection:
            connection.execute(
                """
                INSERT INTO prediction_history
                    (job_title, submitted_data, prediction, created_at)
                VALUES (?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    job_title,
                    json.dumps(submitted_data, ensure_ascii=False),
                    prediction,
                ),
            )


initialize_database()


class FormValidationError(ValueError):
    """Raised when a submitted form value cannot be used for prediction."""


def build_input_matrix(form_data):
    """Apply the saved training transforms and preserve their exact feature order."""
    form_values = {}

    text_values = {}
    for column in TEXT_COLUMNS:
        value = form_data.get(column, TEXT_MISSING_VALUE)
        if value is None:
            value = TEXT_MISSING_VALUE
        text_values[column] = value
        form_values[column] = value

    combined_text = TEXT_JOIN_SEPARATOR.join(text_values[column] for column in TEXT_COLUMNS)
    tfidf_matrix = tfidf_vectorizer.transform([combined_text])

    categorical_values = {}
    for column in CATEGORICAL_COLUMNS:
        value = form_data.get(column, "")
        if value is None or value == "":
            value = CATEGORICAL_MISSING_VALUE
        categorical_values[column] = value
        form_values[column] = value

    categorical_frame = pd.DataFrame(
        [[categorical_values[column] for column in CATEGORICAL_COLUMNS]],
        columns=CATEGORICAL_COLUMNS,
    )
    categorical_matrix = one_hot_encoder.transform(categorical_frame)

    binary_values = []
    for column in BINARY_COLUMNS:
        value = form_data.get(column, "")
        if value not in {"0", "1"}:
            label = FIELD_LABELS.get(column, column)
            raise FormValidationError(f"Choose Yes or No for {label.lower()}.")
        binary_values.append(int(value))
        form_values[column] = value

    binary_matrix = csr_matrix([binary_values])
    input_matrix = hstack(
        [tfidf_matrix, categorical_matrix, binary_matrix],
        format="csr",
    )

    if input_matrix.shape[1] != FEATURE_COUNT:
        raise RuntimeError(
            "The generated input has "
            f"{input_matrix.shape[1]} features; the saved model expects "
            f"{FEATURE_COUNT}."
        )

    return input_matrix, form_values


def render_homepage(form_values=None, result=None, error=None):
    return render_template(
        "index.html",
        text_columns=TEXT_COLUMNS,
        long_text_columns=[column for column in TEXT_COLUMNS if column != "title"],
        categorical_columns=CATEGORICAL_COLUMNS,
        binary_columns=BINARY_COLUMNS,
        field_labels=FIELD_LABELS,
        form_values=form_values or {},
        result=result,
        error=error,
    )


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_homepage()

    try:
        input_matrix, form_values = build_input_matrix(request.form)
    except FormValidationError as error:
        return render_homepage(request.form.to_dict(), error=str(error)), 400

    prediction = int(model.predict(input_matrix)[0])
    prediction_label = "Genuine Job" if prediction == 0 else "Potential Fraud"
    submitted_data = request.form.to_dict()
    save_prediction(
        submitted_data.get("title", ""),
        submitted_data,
        prediction_label,
    )
    result = {
        "prediction": prediction,
        "label": prediction_label,
        "description": (
            "The model classified this posting as not fraudulent."
            if prediction == 0
            else "The model flagged this posting as potentially fraudulent."
        ),
    }
    return render_homepage(form_values, result=result)


@app.route("/history")
def history():
    with closing(sqlite3.connect(DATABASE_PATH)) as connection:
        connection.row_factory = sqlite3.Row
        predictions = connection.execute(
            """
            SELECT job_title, prediction, created_at
            FROM prediction_history
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    return render_template("history.html", predictions=predictions)


@app.errorhandler(500)
def handle_internal_error(_error):
    app.logger.exception("An unexpected error occurred while processing a request.")
    return render_homepage(error="The prediction could not be completed. Please try again."), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
