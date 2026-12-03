# ScamShield – AI-Powered Fake Job Detection

ScamShield is a Python project that analyzes job postings for signals associated
with fraudulent listings. It combines job-posting text and structured attributes,
uses a trained LinearSVC model for predictions, and provides a Flask interface
with locally stored prediction history.

## Problem statement

Fake job postings can mislead applicants, collect personal information, or expose
job seekers to financial and identity-related risks. ScamShield explores how
machine learning can help flag potentially fraudulent postings for further review.

## Project objectives

- Inspect and preprocess the fake-job-posting dataset.
- Compare six classification algorithms using fraud-class metrics.
- Select and save a fitted model together with its preprocessing objects.
- Provide a web form for checking a posting and viewing prior predictions.
- Preserve the submitted job details and result in a local SQLite database.

## Technologies

- **Python** for the application and ML workflow.
- **Pandas and NumPy** for data handling and numeric operations.
- **Scikit-learn** for preprocessing, model training, and evaluation.
- **TF-IDF** for converting job-posting text into numeric features.
- **Matplotlib and Seaborn** for model-comparison and confusion-matrix charts.
- **Flask** for the web application.
- **SQLite** for local prediction history.
- **Joblib** for saving and loading the fitted model and preprocessing objects.
- **HTML and CSS** for the responsive web interface.

## Dataset

Place `fake_job_postings.csv` in the project root. The current dataset contains
17,880 rows and 18 columns:

`job_id`, `title`, `location`, `department`, `salary_range`, `company_profile`,
`description`, `requirements`, `benefits`, `telecommuting`, `has_company_logo`,
`has_questions`, `employment_type`, `required_experience`, `required_education`,
`industry`, `function`, and `fraudulent`.

The target is `fraudulent`: `0` indicates a non-fraudulent posting and `1`
indicates a fraudulent posting. The current data has 17,014 non-fraudulent and
866 fraudulent postings, so the classes are imbalanced.

The dataset source and license are not documented in this project. Confirm the
dataset's terms before redistributing it or publishing the CSV.

## Preprocessing and feature construction

`preprocess.py` performs the following steps:

1. Drops `job_id` and separates `fraudulent` from the input features.
2. Splits raw inputs and target into an 80/20 stratified train/test split using
   `random_state=42`.
3. Fills missing text with empty strings and missing categorical values with
   `"Unknown"`. The three binary features are kept numeric.
4. Combines `title`, `company_profile`, `description`, `requirements`, and
   `benefits` in that order, separated by spaces.
5. Fits TF-IDF (`max_features=5000`, English stop words) and OneHotEncoder on
   training data only, then transforms test data with those fitted objects.
6. Combines the TF-IDF, one-hot categorical, and binary matrices in that order
   as sparse features.

The saved LinearSVC artifact expects 9,886 features: 5,000 TF-IDF features,
4,883 one-hot categorical features, and 3 binary features. The exact feature
names and ordering are stored with the artifact and checked by the Flask app.

## Model comparison

The following metrics are for the fraudulent class (label `1`), using the
project's recorded held-out evaluation:

| Algorithm | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Logistic Regression | 70.98% | 91.91% | 80.10% |
| Multinomial Naive Bayes | 98.57% | 39.88% | 56.79% |
| Decision Tree | 68.72% | 77.46% | 72.83% |
| Random Forest | 92.80% | 67.05% | 77.00% |
| LinearSVC | 88.55% | 84.97% | 86.73% |
| KNN | 88.64% | 67.63% | 76.72% |

**LinearSVC is the selected model** because it has the highest fraud-class
F1-score in this comparison. Precision measures how many fraud predictions were
correct; recall measures how many fraudulent postings were detected; F1-score
balances precision and recall.

## Flask application and prediction history

`app.py` loads `scamshield_model.joblib` when the application starts. The
homepage accepts the job fields used by the preprocessing pipeline, applies the
saved TF-IDF vectorizer and OneHotEncoder, preserves the training feature order,
and displays either **Genuine Job** or **Potential Fraud**.

Successful predictions are saved in the automatically created `scamshield.db`
SQLite database. The `prediction_history` table records the job title, submitted
job information as JSON text, prediction result, and timestamp. Use the History
link in the app to review prior checks. The database is local to the application
host and is excluded from Git by `.gitignore`.

Predictions are AI-based assessments, not guarantees. Independently verify
employers and job offers before sharing personal information or accepting a role.

## Setup and run

Use Python 3.11 or later. From the project root, create and activate a virtual
environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The project folder currently includes `scamshield_model.joblib`. If the
artifact is missing and the dataset is available, recreate it with:

```powershell
python save_model.py
```

This export path fits the selected LinearSVC and its preprocessing objects; it
does not train the other five comparison models.

Start the web application:

```powershell
python app.py
```

Open <http://127.0.0.1:5000/> in a browser. The SQLite database is created
automatically on startup.

## Evaluation, charts, and tests

Run the full preprocessing and six-model evaluation workflow with:

```powershell
python preprocess.py
```

This script writes actual test-set predictions to `model_predictions.csv`.
Generate the metric comparison and confusion-matrix charts with:

```powershell
python model_comparison.py
python confusion_matrix_visualization.py
```

Run the Flask application tests with:

```powershell
python test_app.py
```

**Latest test result: 9/9 passed.** The tests use a temporary SQLite database
and do not add test records to the application's local database.

## Application screenshots

No application screenshots are currently present in the project. The existing
PNG files are model evaluation charts, not screenshots of the web interface.

## Current project structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── check_dataset.py
├── confusion_matrix_visualization.py
├── confusion_matrices.png
├── fake_job_postings.csv
├── model_comparison.py
├── model_comparison.png
├── model_predictions.csv
├── preprocess.py
├── save_model.py
├── scamshield.db                 # local database; ignored by Git
├── scamshield_model.joblib       # required fitted model artifact
├── test_app.py
├── static/
│   └── style.css
└── templates/
    ├── history.html
    └── index.html
```

## Limitations

- Evaluation metrics come from one stratified train/test split and may not
  represent performance on new sources or future postings.
- The target classes are imbalanced, and models can produce false positives or
  miss fraudulent postings.
- The application provides a model prediction, not a verification of an employer,
  job offer, or company identity.
- The dataset's provenance and redistribution terms are not recorded here.
- Submitted job details are stored in the local SQLite database; protect access
  to the host and database file appropriately.
