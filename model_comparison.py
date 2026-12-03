from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


# Store the fraud-class metrics already obtained; this script does not train models.
comparison_data = {
    "Algorithm": [
        "Logistic Regression",
        "Multinomial Naive Bayes",
        "Decision Tree",
        "Random Forest",
        "LinearSVC",
        "KNN",
    ],
    "Precision": [0.7098, 0.9857, 0.6872, 0.9280, 0.8855, 0.8864],
    "Recall": [0.9191, 0.3988, 0.7746, 0.6705, 0.8497, 0.6763],
    "F1-score": [0.8010, 0.5679, 0.7283, 0.7700, 0.8673, 0.7672],
}

# Create a DataFrame for the comparison and reshape it for grouped plotting.
comparison_df = pd.DataFrame(comparison_data)
plot_data = comparison_df.melt(
    id_vars="Algorithm",
    var_name="Metric",
    value_name="Score",
)

# Draw a grouped bar chart for precision, recall, and F1-score.
sns.set_theme(style="whitegrid")
figure, axis = plt.subplots(figsize=(12, 6))
sns.barplot(
    data=plot_data,
    x="Algorithm",
    y="Score",
    hue="Metric",
    ax=axis,
)
axis.set_title("Fraud-Class Model Comparison")
axis.set_xlabel("Machine Learning Algorithm")
axis.set_ylabel("Score")
axis.set_ylim(0, 1.05)
axis.tick_params(axis="x", rotation=20)
axis.legend(title="Metric")
figure.tight_layout()

# Save the chart beside this script, then display it.
chart_path = Path(__file__).resolve().with_name("model_comparison.png")
figure.savefig(chart_path, dpi=300, bbox_inches="tight")
print(f"Comparison chart saved to: {chart_path}")
print("\nFraud-class metric comparison:")
print(comparison_df.to_string(index=False))
plt.show()
