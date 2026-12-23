"""Checks how many different messages dataset.csv really contains and whether the
train/validation/test split (same settings as train_classifier.py) shares them."""
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("dataset.csv")
df["template"] = df.text.str.replace(r"\s*\[ref \d+\]", "", regex=True)
print("rows:", len(df), "unique texts:", df.text.nunique(), "templates:", df.template.nunique())
print("rows per template:", df.template.value_counts().min(), "to", df.template.value_counts().max())

y = df.label.map({"blackmail": 0, "defamation": 1, "benign": 2})
train, tmp = train_test_split(df, test_size=0.30, stratify=y, random_state=42)
val, test = train_test_split(tmp, test_size=0.50, stratify=y[tmp.index], random_state=42)
print("templates in training set:", train.template.nunique())
for name, part in [("validation", val), ("test", test)]:
    print(name, len(part), "| template also in training:", part.template.isin(train.template).sum(),
          "| identical text in training:", part.text.isin(train.text).sum())
