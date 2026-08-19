"""Phase 9 - Interpretabilite: attribution par token sur 3 exemples de test
(correct / faux / hesitant), via gradient x input, rendue en figures/."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import build_phase3_dataset, FIGURES_DIR

torch.manual_seed(0)

df_sub = build_phase3_dataset()
FORBIDDEN = sorted(set(df_sub["shape"].str.lower().tolist()) | {
    "lights", "triangles", "circles", "circular", "spheres", "spherical",
    "disks", "discs", "disc", "fireballs", "cigars", "diamonds", "ovals",
    "rectangles", "cylinders", "cones", "crosses", "eggs", "chevrons",
    "teardrops", "flashes", "formations", "changings",
})
STEMS = sorted({w[:4] for w in FORBIDDEN if len(w) >= 4} | {w for w in FORBIDDEN if len(w) < 4})


def strip_forbidden(text):
    out = text
    for stem in STEMS:
        out = re.sub(rf"{re.escape(stem)}\w*", "[MASK]", out, flags=re.IGNORECASE)
    return out


df_sub["comments_stripped"] = df_sub["comments"].apply(strip_forbidden)
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
y = df_sub["shape"].map(label_to_idx).values
X_text = df_sub["comments_stripped"].tolist()
X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
MAX_LEN = 24

vocab = {}
for t in X_train_text:
    for w in t.lower().split():
        vocab.setdefault(w, len(vocab))
PAD = len(vocab)


def tokenize(text):
    return text.lower().split()[:MAX_LEN]


def encode(text):
    ids = [vocab[w] for w in tokenize(text) if w in vocab]
    ids += [PAD] * (MAX_LEN - len(ids))
    return ids


Xtr = torch.tensor([encode(t) for t in X_train_text])
Xval = torch.tensor([encode(t) for t in X_val_text])
ytr = torch.tensor(y_train, dtype=torch.long)
yval = torch.tensor(y_val, dtype=torch.long)


class Model(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_classes, pad):
        super().__init__()
        self.pad = pad
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=pad)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward_from_emb(self, e, x):
        mask = (x != self.pad).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.mlp(pooled)

    def forward(self, x):
        return self.forward_from_emb(self.emb(x), x)


model = Model(len(vocab), 32, len(classes), PAD)
opt = torch.optim.Adam(model.parameters(), lr=0.002)
crit = nn.CrossEntropyLoss()
n = len(Xtr)
for ep in range(25):
    model.train()
    perm = torch.randperm(n)
    for i in range(0, n, 64):
        idx = perm[i:i + 64]
        opt.zero_grad()
        loss = crit(model(Xtr[idx]), ytr[idx])
        loss.backward()
        opt.step()
model.eval()

with torch.no_grad():
    logits_val = model(Xval)
    probs_val = torch.softmax(logits_val, dim=1)
    preds_val = probs_val.argmax(1)

correct_mask = preds_val == yval
wrong_mask = ~correct_mask
# "torn between two": faible marge entre le top-1 et le top-2 softmax
top2 = probs_val.topk(2, dim=1).values
margin = (top2[:, 0] - top2[:, 1])
torn_idx = margin.argsort()[:20]  # 20 plus faibles marges, on en choisit un correct-ambigu

correct_idx = correct_mask.nonzero(as_tuple=True)[0]
wrong_idx = wrong_mask.nonzero(as_tuple=True)[0]

# On choisit : 1 exemple correct avec bonne marge, 1 faux, 1 avec marge minimale
ex_correct = correct_idx[margin[correct_idx].argmax()].item()
ex_wrong = wrong_idx[0].item() if len(wrong_idx) else correct_idx[1].item()
ex_torn = torn_idx[0].item()

examples = [("Correct (marge forte)", ex_correct), ("Faux", ex_wrong), ("Hesitant (marge faible)", ex_torn)]


def attribute(idx):
    x = Xval[idx:idx + 1]
    e = model.emb(x).detach().clone().requires_grad_(True)
    out = model.forward_from_emb(e, x)
    pred_class = out.argmax(1).item()
    out[0, pred_class].backward()
    grad_x_input = (e.grad * e).sum(-1).squeeze(0).detach().numpy()  # (T,)
    tokens = tokenize(X_val_text[idx])
    scores = grad_x_input[:len(tokens)]
    return tokens, scores, pred_class


fig, axes = plt.subplots(3, 1, figsize=(10, 9))
for ax, (label, idx) in zip(axes, examples):
    tokens, scores, pred_class = attribute(idx)
    true_class = classes[yval[idx].item()]
    pred_name = classes[pred_class]
    probs_top = probs_val[idx].detach().numpy()
    top1p, top2p = np.sort(probs_top)[::-1][:2]
    colors = ["crimson" if s > 0 else "steelblue" for s in scores]
    ax.bar(range(len(tokens)), scores, color=colors)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=60, ha="right", fontsize=8)
    ax.set_title(f"{label} | vrai={true_class} pred={pred_name} | "
                 f"top1={top1p*100:.0f}% top2={top2p*100:.0f}%")
    ax.axhline(0, color="black", linewidth=0.5)
    print(f"\n=== {label} ===")
    print(f"Texte (masque): {X_val_text[idx]}")
    print(f"Vrai={true_class}  Predit={pred_name}  probas top1/top2={top1p:.2f}/{top2p:.2f}")
    print("Tokens tries par attribution (gradient x input), les plus positifs d'abord:")
    order = np.argsort(scores)[::-1]
    for i in order[:5]:
        print(f"  {tokens[i]:15s} {scores[i]:+.4f}")

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase9_attribution.png"), dpi=110)
print("\nFigure sauvee: figures/phase9_attribution.png")
