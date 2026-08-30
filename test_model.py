from transformers import pipeline

model = pipeline(
    "text-classification",
    model="./model",
    tokenizer="./model"
)

text = input("Enter feedback: ")
result = model(text)[0]

print("Sentiment:", result["label"])
print("Confidence:", round(result["score"] * 100, 2), "%")
