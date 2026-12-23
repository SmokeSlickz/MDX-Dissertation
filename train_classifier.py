"""Module 1 - NLP threat classifier: fine-tune a multilingual BERT model with LoRA.
Usage: python train_classifier.py --data dataset.csv --model UBC-NLP/MARBERT
dataset.csv columns: text, label (blackmail|defamation|benign), lang (ar|en|mixed)
"""
import argparse, json
import numpy as np, pandas as pd, torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, EarlyStoppingCallback)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

LABELS = ["blackmail", "defamation", "benign"]
L2I = {l: i for i, l in enumerate(LABELS)}

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--model", default="UBC-NLP/MARBERT")
ap.add_argument("--epochs", type=int, default=10)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)

df = pd.read_csv(a.data)
df["y"] = df["label"].map(L2I)
# stratified 70/15/15 split
train, tmp = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=a.seed)
val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["y"], random_state=a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
def enc(d):
    ds = Dataset.from_pandas(d[["text", "y"]].rename(columns={"y": "labels"}), preserve_index=False)
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=128), batched=True)
tr, va, te = enc(train), enc(val), enc(test)

base = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=3, use_safetensors=True)
lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16, lora_dropout=0.1,
                  target_modules=["query", "value"])
model = get_peft_model(base, lora)
model.print_trainable_parameters()

def metrics(p):
    pred = p.predictions.argmax(-1)
    rep = classification_report(p.label_ids, pred, output_dict=True, zero_division=0)
    return {"macro_f1": rep["macro avg"]["f1-score"], "accuracy": rep["accuracy"]}

args = TrainingArguments(output_dir="out", num_train_epochs=a.epochs, learning_rate=a.lr,
    per_device_train_batch_size=a.batch, per_device_eval_batch_size=32, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
    metric_for_best_model="macro_f1", logging_strategy="epoch", seed=a.seed)
trainer = Trainer(model=model, args=args, train_dataset=tr, eval_dataset=va,
    data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
trainer.train()

# Final evaluation on the held-out test set
pred = trainer.predict(te).predictions.argmax(-1)
print(classification_report(test["y"], pred, target_names=LABELS, digits=2))
cm = confusion_matrix(test["y"], pred)
print(cm)
json.dump({"confusion_matrix": cm.tolist(), "log": trainer.state.log_history},
          open("results.json", "w"), indent=2)
