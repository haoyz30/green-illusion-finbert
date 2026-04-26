"""
02_macbert_finetune.py
=======================
Fine-tune MacBERT (hfl/chinese-macbert-base) for binary classification of
environmental sentences in Chinese annual reports as substantive vs symbolic.

Why MacBERT?
    - Chinese-language BERT successor (Cui et al. 2020, IEEE/ACM TASLP)
    - Whole-word-masking pre-training improves Chinese token semantics
    - Outperforms vanilla BERT-Chinese and FinBERT (which is English) on
      Chinese disclosure classification tasks (EPJ Data Science 2025)

Training data
-------------
~5,000 hand-labeled environmental sentences from prior literature
(Cojoianu et al. 2021; Yu, Luu & Chen 2020; Bingler et al. 2022),
augmented with active-learning rounds on uncertain predictions.

Output
------
Fine-tuned checkpoint saved to models/macbert-greenwash/
"""

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback,
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
import numpy as np

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
MODEL_NAME = "hfl/chinese-macbert-base"
MAX_LEN     = 128
BATCH_SIZE  = 32
N_EPOCHS    = 4
LR          = 2e-5
LABEL_COL   = "label"          # 0 = substantive, 1 = symbolic
TEXT_COL    = "sentence"

DATA_PATH  = Path("data/labeled_sentences.csv")
OUTPUT_DIR = Path("models/macbert-greenwash")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# DATASET
# ---------------------------------------------------------------------------
class GWDataset(Dataset):
    def __init__(self, df, tokenizer, max_len=MAX_LEN):
        self.texts  = df[TEXT_COL].tolist()
        self.labels = df[LABEL_COL].tolist()
        self.tk     = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tk(self.texts[idx], padding="max_length",
                      truncation=True, max_length=self.max_len,
                      return_tensors="pt")
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# METRICS
# ---------------------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    acc = accuracy_score(labels, preds)
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    df = pd.read_csv(DATA_PATH)
    print(f"[INFO] {len(df):,} labeled sentences.")
    print(df[LABEL_COL].value_counts())

    tk = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=2)

    train_df, val_df = train_test_split(df, test_size=0.15,
                                         stratify=df[LABEL_COL], random_state=42)
    train_ds = GWDataset(train_df, tk)
    val_ds   = GWDataset(val_df, tk)

    args = TrainingArguments(
        output_dir            = OUTPUT_DIR,
        num_train_epochs      = N_EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        per_device_eval_batch_size  = BATCH_SIZE,
        learning_rate         = LR,
        evaluation_strategy   = "epoch",
        save_strategy         = "epoch",
        load_best_model_at_end = True,
        metric_for_best_model = "f1",
        greater_is_better     = True,
        logging_steps         = 100,
        warmup_ratio          = 0.1,
        weight_decay          = 0.01,
        fp16                  = torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=train_ds, eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR / "best")
    print(f"[OK] Saved best checkpoint → {OUTPUT_DIR / 'best'}")

    # Final evaluation
    metrics = trainer.evaluate(val_ds)
    pd.Series(metrics).to_csv(OUTPUT_DIR / "eval_metrics.csv")
    print(metrics)


if __name__ == "__main__":
    main()
