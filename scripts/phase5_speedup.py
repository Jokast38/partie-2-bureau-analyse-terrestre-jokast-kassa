"""Phase 5 - Reproduire le score de la Phase 3 plus vite (wall-clock), meme
split/classes, en changeant un seul "bouton" a la fois et en mesurant l'effet
individuel de chacun."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import build_phase3_dataset, FIGURES_DIR

torch.set_num_threads(os.cpu_count() or 1)

df_sub = build_phase3_dataset()
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
X_text = df_sub["comments"].tolist()
y = df_sub["shape"].map(label_to_idx).values
X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
n_classes = len(classes)


def make_vocab(texts, max_len):
    vocab = {}
    for t in texts:
        for w in t.lower().split():
            vocab.setdefault(w, len(vocab))
    PAD = len(vocab)

    def encode(text):
        ids = [vocab[w] for w in text.lower().split() if w in vocab][:max_len]
        return ids + [PAD] * (max_len - len(ids))
    return vocab, PAD, encode


class Model(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_classes, pad):
        super().__init__()
        self.pad = pad
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=pad)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        e = self.emb(x)
        mask = (x != self.pad).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.mlp(pooled)


def run(emb_dim, max_len, batch, epochs, lr, label, seed=0):
    torch.manual_seed(seed)
    vocab, PAD, encode = make_vocab(X_train_text, max_len)
    Xtr = torch.tensor([encode(t) for t in X_train_text])
    Xval = torch.tensor([encode(t) for t in X_val_text])
    ytr = torch.tensor(y_train, dtype=torch.long)
    yval = torch.tensor(y_val, dtype=torch.long)
    model = Model(len(vocab), emb_dim, n_classes, PAD)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = crit(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
    wall = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        acc = (model(Xval).argmax(1) == yval).float().mean().item()
    print(f"[{label}] wall={wall:.3f}s  acc={acc*100:.1f}%  (emb={emb_dim} max_len={max_len} "
          f"batch={batch} epochs={epochs} lr={lr})")
    return wall, acc


print("=== Baseline (config exacte de la Phase 3) ===")
wall_base, acc_base = run(emb_dim=32, max_len=24, batch=64, epochs=25, lr=0.002, label="baseline")

print("\n=== Effet individuel de chaque bouton (1 seul change a la fois vs baseline) ===")
knobs = []
w, a = run(emb_dim=32, max_len=24, batch=256, epochs=25, lr=0.002, label="batch 64->256")
knobs.append(("batch_size 64->256", w, a))
w, a = run(emb_dim=32, max_len=12, batch=64, epochs=25, lr=0.002, label="max_len 24->12")
knobs.append(("max_len 24->12", w, a))
w, a = run(emb_dim=16, max_len=24, batch=64, epochs=25, lr=0.002, label="emb_dim 32->16")
knobs.append(("emb_dim 32->16", w, a))
w, a = run(emb_dim=32, max_len=24, batch=64, epochs=12, lr=0.004, label="epochs 25->12, lr x2")
knobs.append(("epochs 25->12 + lr x2", w, a))

print("\n=== Config combinee (tous les boutons gagnants ensemble) ===")
wall_opt, acc_opt = run(emb_dim=16, max_len=12, batch=256, epochs=12, lr=0.004, label="combinee")

speedup = wall_base / wall_opt
print(f"\nSpeedup: {wall_base:.3f}s -> {wall_opt:.3f}s = x{speedup:.2f}")
print(f"Score baseline: {acc_base*100:.1f}%  Score optimise: {acc_opt*100:.1f}%")

plt.figure(figsize=(6, 4))
plt.bar(["baseline\n(Phase 3)", "optimise\n(combine)"], [wall_base, wall_opt], color=["gray", "steelblue"])
plt.ylabel("Temps d'entrainement (s, wall-clock)")
plt.title(f"Phase 5 - Speedup x{speedup:.2f} (acc {acc_base*100:.0f}% -> {acc_opt*100:.0f}%)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase5_speedup.png"), dpi=110)
print("Figure sauvee: figures/phase5_speedup.png")

print("\nRESUME boutons individuels:")
for name, w, a in knobs:
    print(f"  {name}: wall={w:.3f}s (x{wall_base/w:.2f} vs base) acc={a*100:.1f}%")
