"""Phase 7 - Batch size 4: montrer ce qui casse (BatchNorm), corriger en
MODIFIANT LE MODELE (BatchNorm -> LayerNorm), pas en changeant le batch size."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
MAX_LEN = 24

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


class ModelBN(nn.Module):
    """Modele avec BatchNorm1d dans le MLP (statistiques de batch -> fragile a petit batch)."""
    def __init__(self, vocab_size, emb_dim, n_classes, pad):
        super().__init__()
        self.pad = pad
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=pad)
        self.fc1 = nn.Linear(emb_dim, 64)
        self.bn = nn.BatchNorm1d(64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        e = self.emb(x)
        mask = (x != self.pad).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        h = self.act(self.bn(self.fc1(pooled)))
        return self.fc2(h)


class ModelLN(nn.Module):
    """Meme modele, BatchNorm remplace par LayerNorm (statistiques par exemple,
    insensible a la taille du batch) -> fix par modification du MODELE."""
    def __init__(self, vocab_size, emb_dim, n_classes, pad):
        super().__init__()
        self.pad = pad
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=pad)
        self.fc1 = nn.Linear(emb_dim, 64)
        self.ln = nn.LayerNorm(64)
        self.act = nn.ReLU()
        self.fc2 = nn.Linear(64, n_classes)

    def forward(self, x):
        e = self.emb(x)
        mask = (x != self.pad).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        h = self.act(self.ln(self.fc1(pooled)))
        return self.fc2(h)


def train_and_eval(model_cls, batch, epochs=15, lr=0.002):
    torch.manual_seed(0)
    model = model_cls(len(vocab), 32, n_classes, PAD)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    n = len(Xtr)
    train_losses, val_losses = [], []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        n_batches = 0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            if len(idx) < 2 and isinstance(model, ModelBN):
                continue  # BatchNorm plante litteralement sur un batch de taille 1 en mode train
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
            n_batches += 1
        train_losses.append(ep_loss / n)
        model.eval()
        with torch.no_grad():
            val_losses.append(crit(model(Xval), yval).item())
    model.eval()
    with torch.no_grad():
        acc = (model(Xval).argmax(1) == yval).float().mean().item()
    return train_losses, val_losses, acc


print("=== BatchNorm, batch_size=64 (normal) ===")
tr_bn64, va_bn64, acc_bn64 = train_and_eval(ModelBN, batch=64)
print(f"acc={acc_bn64*100:.1f}%")

print("\n=== BatchNorm, batch_size=4 (CASSE) ===")
tr_bn4, va_bn4, acc_bn4 = train_and_eval(ModelBN, batch=4)
print(f"acc={acc_bn4*100:.1f}% (statistiques de batch tres bruitees sur 4 exemples "
      f"-> normalisation instable, la loss de val devient erratique)")

print("\n=== LayerNorm (FIX: modele modifie, pas le batch), batch_size=4 ===")
tr_ln4, va_ln4, acc_ln4 = train_and_eval(ModelLN, batch=4)
print(f"acc={acc_ln4*100:.1f}%")

print("\n=== LayerNorm, meme batch_size que Phase 6 (64), pour comparaison ===")
tr_ln64, va_ln64, acc_ln64 = train_and_eval(ModelLN, batch=64)
print(f"acc={acc_ln64*100:.1f}%")

print(f"\nRESUME:")
print(f"  BatchNorm batch=64: {acc_bn64*100:.1f}%")
print(f"  BatchNorm batch=4:  {acc_bn4*100:.1f}%  <- casse")
print(f"  LayerNorm batch=4:  {acc_ln4*100:.1f}%  <- fixe (modele change, pas le batch)")
print(f"  LayerNorm batch=64: {acc_ln64*100:.1f}%")
print("\nLa dependance au batch_size: BatchNorm calcule sa moyenne/variance sur les exemples DU BATCH "
      "courant -> avec batch=4, ces statistiques sont tres bruitees (voire degenerees si un batch de "
      "taille 1 est genere), ce qui rend l'entrainement instable et instable ENTRE experiences. "
      "LayerNorm normalise chaque exemple independamment des autres -> invariant a batch_size.")
print("\nQuestion: peut-on predire en batch_size=1 (inference) avec l'ANCIEN modele BatchNorm ? "
      "Oui techniquement (model.eval() utilise les statistiques globales apprises, pas celles du batch), "
      "mais seulement APRES un entrainement stable -- si l'entrainement a batch=4 a deja corrompu les "
      "statistiques courantes (running_mean/running_var), les predictions en batch=1 heriteront de ce bruit.")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(va_bn64, label="BatchNorm batch=64")
axes[0].plot(va_bn4, label="BatchNorm batch=4")
axes[0].set_title("Avant fix: BatchNorm casse a batch=4")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Val loss"); axes[0].legend()

axes[1].plot(va_ln4, label="LayerNorm batch=4")
axes[1].plot(va_ln64, label="LayerNorm batch=64")
axes[1].set_title("Apres fix: LayerNorm stable quel que soit batch_size")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val loss"); axes[1].legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase7_batchsize4.png"), dpi=110)
print("\nFigure sauvee: figures/phase7_batchsize4.png")
