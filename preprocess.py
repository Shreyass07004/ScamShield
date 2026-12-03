import os
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


# Locate the original CSV next to this script.
dataset_path = Path(__file__).resolve().parent / "fake_job_postings.csv"

# Load the CSV into memory; this script does not write to the original file.
data = pd.read_csv(dataset_path)

# Count missing values in the original dataset before preprocessing.
missing_values_before = int(data.isna().sum().sum())

# Remove the job identifier because it is not a useful model input.
data = data.drop(columns=["job_id"])

# Separate the fraud label from the input features.
target = data["fraudulent"]
features = data.drop(columns=["fraudulent"])

# Split the raw inputs and target before fitting any text or categorical transformers.
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42,
    stratify=target,
)

# Define the text, categorical, and binary input columns.
text_columns = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]
features[text_columns] = features[text_columns].fillna("")

# Fill missing structured categorical values with "Unknown".
# Keep salary_range so it can be compared later.
categorical_columns = [
    "location",
    "department",
    "salary_range",
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]
binary_columns = ["telecommuting", "has_company_logo", "has_questions"]

# Copy each split so the original inputs remain unchanged.
train_features = X_train_raw.copy()
test_features = X_test_raw.copy()

# Apply the existing fixed-value missing-data handling to each split.
for split_features in (train_features, test_features):
    split_features[text_columns] = split_features[text_columns].fillna("")
    split_features[categorical_columns] = split_features[categorical_columns].fillna(
        "Unknown"
    )

# Leave the binary columns unchanged and combine text columns separately in each split.
train_features["combined_text"] = train_features[text_columns].agg(" ".join, axis=1)
test_features["combined_text"] = test_features[text_columns].agg(" ".join, axis=1)

# Reassemble processed rows for the existing missing-value and data summaries.
processed_data = pd.concat([train_features, test_features]).sort_index()
processed_data["fraudulent"] = target

# Count remaining missing values and find only columns that still contain them.
missing_by_column = processed_data.isna().sum()
missing_values_after = int(missing_by_column.sum())
columns_still_missing = missing_by_column[missing_by_column > 0]

# Display the missing-value totals and any columns that still contain missing values.
print("\nMissing-value summary:")
print(f"Total missing values before preprocessing: {missing_values_before:,}")
print(f"Total missing values after preprocessing: {missing_values_after:,}")
if columns_still_missing.empty:
    print("Columns still containing missing values: None")
else:
    print("Columns still containing missing values:")
    print(columns_still_missing.to_string())

# Build model inputs without the original text fields to avoid duplicate text features.
model_features = processed_data.drop(columns=text_columns + ["fraudulent"])

# Fit TF-IDF on training text only, then transform the testing text.
tfidf_vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
tfidf_train_matrix = tfidf_vectorizer.fit_transform(train_features["combined_text"])
tfidf_test_matrix = tfidf_vectorizer.transform(test_features["combined_text"])
tfidf_feature_names = tfidf_vectorizer.get_feature_names_out()

# Fit the encoder on training categories only; ignore categories first seen in testing.
categorical_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
categorical_train_matrix = categorical_encoder.fit_transform(
    train_features[categorical_columns]
)
categorical_test_matrix = categorical_encoder.transform(
    test_features[categorical_columns]
)

# Keep binary columns numerical and convert them to sparse matrices for combination.
binary_train_features = train_features[binary_columns]
binary_test_features = test_features[binary_columns]

# Combine training and testing feature matrices separately in sparse CSR format.
X_train = hstack(
    [
        tfidf_train_matrix,
        categorical_train_matrix,
        csr_matrix(binary_train_features.to_numpy()),
    ],
    format="csr",
)
X_test = hstack(
    [
        tfidf_test_matrix,
        categorical_test_matrix,
        csr_matrix(binary_test_features.to_numpy()),
    ],
    format="csr",
)

# Verify that each combined feature matrix matches its separate target.
if X_train.shape[0] != y_train.shape[0]:
    raise ValueError(
        "Training feature and target row counts do not match: "
        f"{X_train.shape[0]} != {y_train.shape[0]}"
    )
if X_test.shape[0] != y_test.shape[0]:
    raise ValueError(
        "Testing feature and target row counts do not match: "
        f"{X_test.shape[0]} != {y_test.shape[0]}"
    )

# Export mode fits only the selected LinearSVC and saves the fitted preprocessing objects.
if os.environ.get("SCAMSHIELD_EXPORT_SELECTED_MODEL") == "1":
    svm_model = LinearSVC(
        class_weight="balanced",
        random_state=42,
        max_iter=5000,
    )
    svm_model.fit(X_train, y_train)

    categorical_feature_names = categorical_encoder.get_feature_names_out(
        categorical_columns
    ).tolist()
    feature_names = (
        tfidf_feature_names.tolist()
        + categorical_feature_names
        + binary_columns
    )
    if len(feature_names) != X_train.shape[1]:
        raise ValueError(
            "Feature-name count does not match the training matrix width: "
            f"{len(feature_names)} != {X_train.shape[1]}"
        )

    model_artifact = {
        "linear_svc": svm_model,
        "tfidf_vectorizer": tfidf_vectorizer,
        "one_hot_encoder": categorical_encoder,
        "preprocessing_config": {
            "text_columns": text_columns,
            "categorical_columns": categorical_columns,
            "binary_columns": binary_columns,
            "combined_text_column": "combined_text",
            "text_join_separator": " ",
            "text_missing_value": "",
            "categorical_missing_value": "Unknown",
            "dropped_columns": ["job_id"],
            "target_column": "fraudulent",
            "feature_block_order": [
                "tfidf_text",
                "one_hot_categorical",
                "binary_numeric",
            ],
            "feature_names": feature_names,
            "feature_count": X_train.shape[1],
            "train_test_split": {
                "test_size": 0.2,
                "random_state": 42,
                "stratify": "fraudulent",
            },
        },
    }
    artifact_path = Path(__file__).resolve().with_name("scamshield_model.joblib")
    joblib.dump(model_artifact, artifact_path)
    print(f"Saved fitted LinearSVC artifact to: {artifact_path}")
    raise SystemExit(0)

# Train Logistic Regression on training data only and predict the held-out test data.
logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)
logistic_model.fit(X_train, y_train)
y_pred = logistic_model.predict(X_test)

# Display processed data, feature matrix shapes, and target distributions.
print("\nFirst 3 combined_text values:")
for row_number, text in enumerate(processed_data["combined_text"].head(3), start=1):
    print(f"{row_number}: {text}")
print("\nProcessed dataset shape:", processed_data.shape)
print("Input feature table shape:", model_features.shape)
print("\nTraining TF-IDF matrix shape:", tfidf_train_matrix.shape)
print("Testing TF-IDF matrix shape:", tfidf_test_matrix.shape)
print("First 10 TF-IDF feature names:", tfidf_feature_names[:10].tolist())
print("\nTraining encoded categorical matrix shape:", categorical_train_matrix.shape)
print("Testing encoded categorical matrix shape:", categorical_test_matrix.shape)
print("Training binary feature shape:", binary_train_features.shape)
print("Testing binary feature shape:", binary_test_features.shape)
print("\nTraining feature matrix shape:", X_train.shape)
print("Training target shape:", y_train.shape)
print("Testing feature matrix shape:", X_test.shape)
print("Testing target shape:", y_test.shape)
print("Training and testing feature/target row counts match.")
print("\nTarget distribution:")
print(target.value_counts(dropna=False))

# Report overall accuracy and metrics focused on the fraudulent class (label 1).
print("\nLogistic Regression evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

# Train Multinomial Naive Bayes on training data only, then predict the test data.
naive_bayes_model = MultinomialNB()
naive_bayes_model.fit(X_train, y_train)
y_pred_nb = naive_bayes_model.predict(X_test)

# Report Multinomial Naive Bayes metrics, including fraudulent-class performance.
print("\nMultinomial Naive Bayes evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred_nb, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred_nb, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred_nb, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred_nb,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred_nb, labels=[0, 1]))

# Train Decision Tree on training data only, then predict the test data.
decision_tree_model = DecisionTreeClassifier(
    class_weight="balanced",
    random_state=42,
)
decision_tree_model.fit(X_train, y_train)
y_pred_tree = decision_tree_model.predict(X_test)

# Report Decision Tree metrics, including fraudulent-class performance.
print("\nDecision Tree Classifier evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_tree):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred_tree, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred_tree, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred_tree, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred_tree,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred_tree, labels=[0, 1]))

# Train Random Forest on training data only, then predict the test data.
random_forest_model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
random_forest_model.fit(X_train, y_train)
y_pred_forest = random_forest_model.predict(X_test)

# Report Random Forest metrics, including fraudulent-class performance.
print("\nRandom Forest Classifier evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_forest):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred_forest, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred_forest, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred_forest, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred_forest,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred_forest, labels=[0, 1]))

# Train LinearSVC on training data only, then predict the test data.
svm_model = LinearSVC(
    class_weight="balanced",
    random_state=42,
    max_iter=5000,
)
svm_model.fit(X_train, y_train)
y_pred_svm = svm_model.predict(X_test)

# Report SVM metrics, including fraudulent-class performance.
print("\nSupport Vector Machine (LinearSVC) evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_svm):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred_svm, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred_svm, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred_svm, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred_svm,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred_svm, labels=[0, 1]))

# Train KNN on training data only, then predict the test data.
knn_model = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
knn_model.fit(X_train, y_train)
y_pred_knn = knn_model.predict(X_test)

# Report KNN metrics, including fraudulent-class performance.
print("\nK-Nearest Neighbors (KNN) evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred_knn):.4f}")
print(
    "Precision (fraudulent class, label 1): "
    f"{precision_score(y_test, y_pred_knn, pos_label=1, zero_division=0):.4f}"
)
print(
    "Recall (fraudulent class, label 1): "
    f"{recall_score(y_test, y_pred_knn, pos_label=1, zero_division=0):.4f}"
)
print(
    "F1-score (fraudulent class, label 1): "
    f"{f1_score(y_test, y_pred_knn, pos_label=1, zero_division=0):.4f}"
)
print("\nClassification report:")
print(
    classification_report(
        y_test,
        y_pred_knn,
        labels=[0, 1],
        target_names=["Not fraudulent (0)", "Fraudulent (1)"],
        zero_division=0,
    )
)
print("Confusion matrix (rows=true labels, columns=predicted labels; order [0, 1]):")
print(confusion_matrix(y_test, y_pred_knn, labels=[0, 1]))

# Save actual held-out labels and predictions so visualizations can reuse them.
prediction_output_path = Path(__file__).resolve().with_name("model_predictions.csv")
prediction_data = pd.DataFrame(
    {
        "actual": y_test.to_numpy(),
        "logistic_regression": y_pred,
        "multinomial_naive_bayes": y_pred_nb,
        "decision_tree": y_pred_tree,
        "random_forest": y_pred_forest,
        "linear_svc": y_pred_svm,
        "knn": y_pred_knn,
    }
)
prediction_data.to_csv(prediction_output_path, index=False)
print(f"\nSaved actual test predictions to: {prediction_output_path}")