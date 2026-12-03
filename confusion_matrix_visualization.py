from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


# Load actual test labels and predictions saved by preprocess.py.
predictions_path = Path(__file__).resolve().with_name("model_predictions.csv")
prediction_data = pd.read_csv(predictions_path)

# Map display names to the prediction columns in the saved results.
model_columns = {
    "Logistic Regression": "logistic_regression",
    "Multinomial Naive Bayes": "multinomial_naive_bayes",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
    "LinearSVC": "linear_svc",
    "KNN": "knn",
}

# Fail explicitly if the saved predictions do not contain the expected columns.
required_columns = {"actual", *model_columns.values()}
missing_columns = required_columns.difference(prediction_data.columns)
if missing_columns:
    raise ValueError(
        "Saved predictions are missing required columns: "
        + ", ".join(sorted(missing_columns))
    )

# Use class order 0 then 1 so matrix rows and columns have consistent labels.
class_labels = ["Not Fraudulent (0)", "Fraudulent (1)"]
figure, axes = plt.subplots(2, 3, figsize=(18, 10))

# Draw one heatmap for each model using its saved, actual test predictions.
for axis, (model_name, prediction_column) in zip(axes.flat, model_columns.items()):
    matrix = confusion_matrix(
        prediction_data["actual"],
        prediction_data[prediction_column],
        labels=[0, 1],
    )
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=axis,
    )
    axis.set_title(model_name)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Actual class")

# Add an overall title and save the complete six-model visualization.
figure.suptitle("Confusion Matrices for ScamShield Models", fontsize=16)
figure.tight_layout(rect=[0, 0, 1, 0.96])

image_path = Path(__file__).resolve().with_name("confusion_matrices.png")
figure.savefig(image_path, dpi=300, bbox_inches="tight")
print(f"Confusion matrix visualization saved to: {image_path}")
plt.show()
