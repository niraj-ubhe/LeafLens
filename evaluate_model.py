
import pandas as pd
from pathlib import Path
from PIL import Image

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from src.prediction import predict_image


# Dataset folder
DATA_DIR = Path("data/reliability_test")

# Load actual labels
labels_df = pd.read_csv(DATA_DIR / "labels.csv")

y_true = []
y_pred = []

print("\nLeafLens Reliability Test")
print("=" * 50)

for _, row in labels_df.iterrows():

    image_path = DATA_DIR / row["filename"]
    actual_class = row["actual_class"]

    # Load image
    image = Image.open(image_path).convert("RGB")

    # Predict disease
    results = predict_image(image)

    predicted_class = results[0]["class_name"]
    confidence = results[0]["confidence"]

    y_true.append(actual_class)
    y_pred.append(predicted_class)

    status = "CORRECT" if actual_class == predicted_class else "INCORRECT"

    print(f"\nImage: {row['filename']}")
    print(f"Actual: {actual_class}")
    print(f"Predicted: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"Result: {status}")


# Calculate evaluation metrics
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, average="macro", zero_division=0
)

recall = recall_score(
    y_true, y_pred, average="macro", zero_division=0
)

f1 = f1_score(
    y_true, y_pred, average="macro", zero_division=0
)


print("\n" + "=" * 50)
print("FINAL EVALUATION RESULTS")
print("=" * 50)

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")


# Detailed classification report
print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_true,
        y_pred,
        zero_division=0
    )
)


# Save predictions
results_df = pd.DataFrame({
    "actual_class": y_true,
    "predicted_class": y_pred
})

results_df.to_csv(
    DATA_DIR / "evaluation_results.csv",
    index=False
)

print("\nResults saved to data/reliability_test/evaluation_results.csv")
