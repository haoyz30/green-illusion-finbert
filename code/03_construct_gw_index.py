"""
03_construct_gw_index.py
=========================
Apply the fine-tuned MacBERT classifier to all extracted environmental
sentences in the corpus, then aggregate to firm-year level greenwashing index.

GW = Percentile(Green Talk) − Percentile(Green Walk)

where:
    Green Talk = symbolic_sentences / (symbolic + substantive)  (firm-year)
    Green Walk = Hua Zheng ESG E-pillar score                    (firm-year)

Output: data/firm_year_gw.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

DATA_DIR  = Path("data")
MODEL_DIR = Path("models/macbert-greenwash/best")

BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# INFERENCE
# ---------------------------------------------------------------------------
class SentenceDataset(Dataset):
    def __init__(self, sentences, tokenizer, max_len=128):
        self.sents = sentences
        self.tk = tokenizer
        self.max_len = max_len

    def __len__(self): return len(self.sents)

    def __getitem__(self, idx):
        return self.tk(self.sents[idx], padding="max_length", truncation=True,
                       max_length=self.max_len, return_tensors="pt")


def classify_corpus(sentences):
    tk = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(DEVICE)
    model.eval()

    ds = SentenceDataset(sentences, tk)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=2)

    preds = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="MacBERT inference"):
            ids = batch["input_ids"].squeeze(1).to(DEVICE)
            am  = batch["attention_mask"].squeeze(1).to(DEVICE)
            logits = model(ids, attention_mask=am).logits
            preds.extend(torch.argmax(logits, dim=-1).cpu().tolist())
    return preds


# ---------------------------------------------------------------------------
# AGGREGATE
# ---------------------------------------------------------------------------
def main():
    # Load extracted sentences (firm, year, sentence)
    sents = pd.read_parquet(DATA_DIR / "env_sentences.parquet")
    print(f"[INFO] {len(sents):,} sentences across {sents['stkcd'].nunique()} firms.")

    # Classify
    sents["label"] = classify_corpus(sents["sentence"].tolist())
    sents["is_symbolic"] = (sents["label"] == 1).astype(int)
    sents["is_substantive"] = (sents["label"] == 0).astype(int)

    # Firm-year aggregation
    fy = sents.groupby(["stkcd", "year"]).agg(
        n_sym=("is_symbolic", "sum"),
        n_sub=("is_substantive", "sum"),
    ).reset_index()
    fy["green_talk"] = fy["n_sym"] / (fy["n_sym"] + fy["n_sub"]).replace(0, np.nan)

    # Walk: Hua Zheng E-pillar score
    walk = pd.read_parquet(DATA_DIR / "huazheng_e_score.parquet")
    fy = fy.merge(walk, on=["stkcd", "year"], how="left")
    fy = fy.rename(columns={"e_score": "green_walk"})

    # Percentile rank within year, then GW
    fy["talk_pct"] = fy.groupby("year")["green_talk"].rank(pct=True)
    fy["walk_pct"] = fy.groupby("year")["green_walk"].rank(pct=True)
    fy["GW"] = (fy["talk_pct"] - fy["walk_pct"]) * 100   # scaled to [-100, +100]

    fy.to_parquet(DATA_DIR / "firm_year_gw.parquet")
    print(f"[OK] {DATA_DIR / 'firm_year_gw.parquet'}")
    print(fy.describe())


if __name__ == "__main__":
    main()
