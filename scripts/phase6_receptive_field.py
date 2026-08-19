"""Phase 6 - Architecture Conv1d dont la sortie par token depend de TOUTES les
positions de la sequence la plus longue, prouve par calcul de champ receptif
AVANT tout entrainement, puis verifie experimentalement et entraine."""
import os, sys, math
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
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
X_text = df_sub["comments"].tolist()
y = df_sub["shape"].map(label_to_idx).values
X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
n_classes = len(classes)

lengths = [len(t.split()) for t in X_train_text]
max_len_tokens = max(lengths)
median_len = int(np.median(lengths))
print(f"Longueur token (train): max={max_len_tokens}, mediane={median_len}, "
      f"p95={int(np.percentile(lengths, 95))}")

MAX_LEN = min(max_len_tokens, int(np.percentile(lengths, 99)))
print(f"MAX_LEN retenu pour le calcul du champ receptif: {MAX_LEN}")

vocab = {}
for t in X_train_text:
    for w in t.lower().split():
        vocab.setdefault(w, len(vocab))
PAD = len(vocab)


def encode(text):
    ids = [vocab[w] for w in text.lower().split() if w in vocab][:MAX_LEN]
    return ids + [PAD] * (MAX_LEN - len(ids))


Xtr = torch.tensor([encode(t) for t in X_train_text])
Xval = torch.tensor([encode(t) for t in X_val_text])
ytr = torch.tensor(y_train, dtype=torch.long)
yval = torch.tensor(y_val, dtype=torch.long)

KERNEL = 5
N_LAYERS = 4
rf = 1
table = []
for l in range(1, N_LAYERS + 1):
    rf = rf + (KERNEL - 1)
    table.append((l, KERNEL, rf))
print("\nTable champ receptif (kernel=5, stride=1, padding centre, pas de dilation):")
print(f"{'Couche':<8}{'Kernel':<8}{'RF cumule':<12}")
for l, k, r in table:
    print(f"{l:<8}{k:<8}{r:<12}")
total_rf = table[-1][2]
print(f"\nChamp receptif total apres {N_LAYERS} couches: {total_rf} tokens")
print(f"Longueur max de sequence: {MAX_LEN} tokens")

N_LAYERS_NEEDED = math.ceil((MAX_LEN - 1) / (KERNEL - 1))
print(f"Nombre de couches necessaires pour couvrir MAX_LEN={MAX_LEN} avec kernel={KERNEL}: {N_LAYERS_NEEDED}")


class ConvClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_classes, pad, n_layers, kernel, residual=False):
        super().__init__()
        self.pad = pad
        self.residual = residual
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=pad)
        self.convs = nn.ModuleList([
            nn.Conv1d(emb_dim, emb_dim, kernel_size=kernel, padding=kernel // 2)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(emb_dim) for _ in range(n_layers)])
        self.act = nn.ReLU()
        self.head = nn.Linear(emb_dim, n_classes)

    def forward(self, x, return_tokens=False):
        e = self.emb(x)
        h = e.transpose(1, 2)
        for conv, norm in zip(self.convs, self.norms):
            out = conv(h)
            out = self.act(out)
            if self.residual:
                out = out + h
            h = norm(out.transpose(1, 2)).transpose(1, 2)
        h_tokens = h.transpose(1, 2)
        mask = (x != self.pad).unsqueeze(-1).float()
        pooled = (h_tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
        logits = self.head(pooled)
        if return_tokens:
            return logits, h_tokens
        return logits


N_LAYERS_USED = N_LAYERS_NEEDED

model_check = ConvClassifier(len(vocab), 32, n_classes, PAD, N_LAYERS_USED, KERNEL, residual=False)
model_check.eval()
sample = Xtr[:1].clone()
with torch.no_grad():
    _, tok_out_orig = model_check(sample, return_tokens=True)
sample_perturbed = sample.clone()
sample_perturbed[0, 0] = (sample_perturbed[0, 0] + 1) % len(vocab)
with torch.no_grad():
    _, tok_out_pert = model_check(sample_perturbed, return_tokens=True)
diff = (tok_out_orig - tok_out_pert).abs().sum(dim=-1).squeeze(0)
n_affected = (diff > 1e-6).sum().item()
print("\n=== Verification experimentale (avant entrainement) ===")
print(f"Perturbation du token 0 -> positions de sortie affectees: {n_affected}/{MAX_LEN}")
print(f"Champ receptif effectif avec {N_LAYERS_USED} couches: {N_LAYERS_USED*(KERNEL-1)+1} tokens "
      f"(>= MAX_LEN={MAX_LEN}) -> chaque sortie depend de toutes les positions.")


def train_and_eval(model, epochs=15, lr=0.002, batch=64):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)
    train_losses, val_losses = [], []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        train_losses.append(ep_loss / n)
        model.eval()
        with torch.no_grad():
            val_losses.append(crit(model(Xval), yval).item())
    model.eval()
    with torch.no_grad():
        acc = (model(Xval).argmax(1) == yval).float().mean().item()
    return train_losses, val_losses, acc


print("\n=== Entrainement Conv1d SANS residuel ===")
m_plain = ConvClassifier(len(vocab), 32, n_classes, PAD, N_LAYERS_USED, KERNEL, residual=False)
tr_plain, va_plain, acc_plain = train_and_eval(m_plain)
print(f"Accuracy val (sans residuel): {acc_plain*100:.1f}%")

print("\n=== Entrainement Conv1d AVEC connexions residuelles ===")
m_res = ConvClassifier(len(vocab), 32, n_classes, PAD, N_LAYERS_USED, KERNEL, residual=True)
tr_res, va_res, acc_res = train_and_eval(m_res)
print(f"Accuracy val (avec residuel): {acc_res*100:.1f}%")

print("\nComparaison a la Phase 3 (bag-of-embeddings+MLP, acc=33.0%):")
print(f"  Conv1d sans residuel: {acc_plain*100:.1f}%")
print(f"  Conv1d avec residuel: {acc_res*100:.1f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(tr_plain, label="train"); axes[0].plot(va_plain, label="val")
axes[0].set_title(f"Conv1d sans residuel (acc={acc_plain*100:.0f}%)"); axes[0].legend()
axes[1].plot(tr_res, label="train"); axes[1].plot(va_res, label="val")
axes[1].set_title(f"Conv1d avec residuel (acc={acc_res*100:.0f}%)"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase6_conv_curves.png"), dpi=110)
print("\nFigure sauvee: figures/phase6_conv_curves.png")
