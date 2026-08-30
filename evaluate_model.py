import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix

# Load model
model = pipeline(
    "text-classification",
    model="./model",
    tokenizer="./model"
)

# Load test dataset
df = pd.read_csv("data/test.csv")

print("Columns:", df.columns.tolist())
print("Test samples:", len(df))

# Automatically detect text and label columns
text_col = next(
    (c for c in df.columns if c.lower() in ["text", "review", "sentence", "comment", "feedback"]),
    None
)

label_col = next(
    (c for c in df.columns if c.lower() in ["label", "sentiment", "target", "class"]),
    None
)

if text_col is None or label_col is None:
    raise ValueError(
        f"Could not detect columns. Available columns: {df.columns.tolist()}"
    )

print("Text column:", text_col)
print("Label column:", label_col)

texts = df[text_col].astype(str).tolist()
true_labels = df[label_col].tolist()

predictions = []

for text in texts:
    result = model(text)[0]
    predictions.append(result["label"])

# Convert labels to strings for comparison
true_labels = [str(x) for x in true_labels]
predictions = [str(x) for x in predictions]

accuracy = accuracy_score(true_labels, predictions)

precision, recall, f1, _ = precision_recall_fscore_support(
    true_labels,
    predictions,
    average="weighted",
    zero_division=0
)

print("\n===== MODEL EVALUATION =====")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    true_labels,
    predictions,
    zero_division=0
))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(true_labels, predictions))
