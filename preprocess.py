import pandas as pd

label_map = {
    0: "Negative",
    1: "Positive",
    2: "Positive",
    3: "Negative",
    4: "Negative",
    5: "Neutral"
}

for split in ["train", "validation", "test"]:
    df = pd.read_csv(f"data/{split}.csv")
    df["sentiment"] = df["label"].map(label_map)
    df.to_csv(f"data/{split}_processed.csv", index=False)

print("Preprocessing complete.")
