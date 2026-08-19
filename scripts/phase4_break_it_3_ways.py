"""Phase 4 - Casser le modele de la Phase 3 de 3 facons differentes, une a la
fois, puis revenir a la version saine entre chaque experience."""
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

torch.manual_seed(0); np.random.seed(0)

df_sub = build_phase3_dataset()
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
X_text = df_sub["comments"].tolist()
y = df_sub["shape"].map(label_to_idx).values
X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)

vocab = {}
for t in X_train_text:
    for w in t.lower().split():
        vocab.setdefault(w, len(vocab))
PAD = len(vocab); MAX_LEN = 24

def encode(text):
    ids = [vocab[w] for w in text.lower().split() if w in vocab][:MAX_LEN]
    return ids + [PAD] * (MAX_LEN - len(ids))

Xtr = torch.tensor([encode(t) for t in X_train_text])
Xval = torch.tensor([encode(t) for t in X_val_text])
ytr = torch.tensor(y_train, dtype=torch.long)
yval = torch.tensor(y_val, dtype=torch.long)
n_classes = len(classes)
chance = 1.0 / n_classes


class Model(nn.Module):
    """Version saine de la Phase 3, avec un Dropout ajoute (pour pouvoir
    demontrer le bug de mismatch train/eval au point (1))."""
    def __init__(self, vocab_size, emb_dim, n_classes, dropout=0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=vocab_size)
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        e = self.emb(x)
        mask = (x != PAD).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        pooled = self.drop(pooled)
        return self.mlp(pooled)


def train_loop(model, opt, epochs, y_train_used, call_eval_before_val=True, lr_override=None):
    crit = nn.CrossEntropyLoss()
    train_losses, val_losses = [], []
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        ep_loss = 0.0
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            opt.zero_grad()
            out = model(Xtr[idx])
            loss = crit(out, y_train_used[idx])
            loss.backward()
            opt.step()
            ep_loss += loss.item() * len(idx)
        train_losses.append(ep_loss / n)
        if call_eval_before_val:
            model.eval()
        with torch.no_grad():
            vl = crit(model(Xval), yval).item()
        val_losses.append(vl)
    return train_losses, val_losses


EPOCHS = 15
results = {}

# ---------- BUG 1: mismatch train/eval (on OUBLIE model.eval() avant la validation) ----------
print("=== BUG 1: train/eval mismatch (dropout actif pendant l'evaluation) ===")
m1 = Model(len(vocab), 32, n_classes)
opt1 = torch.optim.Adam(m1.parameters(), lr=0.002)
tr1, va1 = train_loop(m1, opt1, EPOCHS, ytr, call_eval_before_val=False)  # BUG: pas de model.eval()
# Test <1min: relancer l'eval 2 fois de suite sans reentrainer -> resultats differents si bug present
m1.eval()  # ici on corrige juste pour le test de diagnostic
with torch.no_grad():
    l_a = nn.CrossEntropyLoss()(m1(Xval), yval).item()
m1.train()  # on remet volontairement en mode train pour reproduire le bug au moment du test
with torch.no_grad():
    l_b1 = nn.CrossEntropyLoss()(m1(Xval), yval).item()
    l_b2 = nn.CrossEntropyLoss()(m1(Xval), yval).item()
print(f"  Signature: 2 evals successives EN MODE TRAIN (dropout actif) donnent des loss differentes: "
      f"{l_b1:.4f} vs {l_b2:.4f} (diff={abs(l_b1-l_b2):.4f})")
print(f"  Test <1min de diagnostic: eval() vs train() sur les memes donnees -> loss stable en eval "
      f"({l_a:.4f}) mais instable en train ({l_b1:.4f}, {l_b2:.4f})")
results["bug1_train_losses"] = tr1
results["bug1_val_losses"] = va1
results["bug1_diag"] = (l_a, l_b1, l_b2)

# ---------- BUG 2: loss descend mais pire que le hasard (bug d'indexation off-by-one) ----------
# Bug reel et classique : au moment de CALCULER l'accuracy de validation, on
# compare les predictions a des labels decales de 1 (erreur d'indexation /
# mauvais alignement d'un LabelEncoder). Le modele apprend correctement
# (loss train descend normalement), mais la METRIQUE elle-meme est fausse,
# ce qui la fait paraitre pire que le hasard.
print("\n=== BUG 2: loss train descend normalement, mais accuracy val pire que le hasard (labels de val decales de 1: bug d'indexation) ===")
m2 = Model(len(vocab), 32, n_classes)
opt2 = torch.optim.Adam(m2.parameters(), lr=0.002)
tr2, va2 = train_loop(m2, opt2, EPOCHS, ytr, call_eval_before_val=True)
m2.eval()
yval_shifted = (yval + 1) % n_classes  # BUG: mauvais alignement des labels de validation
with torch.no_grad():
    val_acc2 = (m2(Xval).argmax(1) == yval_shifted).float().mean().item()
    val_acc2_correct = (m2(Xval).argmax(1) == yval).float().mean().item()
print(f"  Loss train finale: {tr2[-1]:.4f} (descend normalement, le modele apprend correctement)")
print(f"  Accuracy val (avec le bug, labels decales): {val_acc2*100:.1f}% vs hasard {chance*100:.1f}% -> "
      f"{'PIRE que le hasard' if val_acc2 < chance else 'proche du hasard'}")
print(f"  Accuracy val (labels correctement alignes, pour comparaison): {val_acc2_correct*100:.1f}%")
print(f"  Test <1min: recalculer l'accuracy avec un alignement labels/predictions verifie manuellement "
      f"sur 3-4 exemples -> revele immediatement le decalage d'index. Signature: la loss train est saine "
      f"mais la metrique de val est durablement sous le niveau du hasard, ce qui est le signe typique d'un "
      f"bug de PIPELINE (mauvais alignement) plutot que d'un probleme d'apprentissage.")
results["bug2_train_losses"] = tr2
results["bug2_val_acc"] = val_acc2

# ---------- BUG 3: la loss plafonne pour toujours (learning rate beaucoup trop grand) ----------
print("\n=== BUG 3: loss plafonne (learning rate 100x trop grand) ===")
m3 = Model(len(vocab), 32, n_classes, dropout=0.0)
opt3 = torch.optim.Adam(m3.parameters(), lr=0.5)  # LR ~250x trop grand (0.002 -> 0.5)
tr3, va3 = train_loop(m3, opt3, EPOCHS, ytr, call_eval_before_val=True)
plateau_level = np.mean(tr3[-5:])
print(f"  Loss moyenne des 5 dernieres epochs: {plateau_level:.4f}")
print(f"  ln(n_classes) = ln({n_classes}) = {math.log(n_classes):.4f} (loss d'un modele qui devine au hasard)")
print(f"  Test <1min: si loss stagne pres de ln(n_classes) et n'en bouge plus malgre les epochs -> LR "
      f"beaucoup trop eleve, les poids oscillent/divergent au lieu de converger.")
results["bug3_train_losses"] = tr3
results["bug3_val_losses"] = va3

# ---------- Figures ----------
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot([l_a, l_b1, l_b2], marker="o")
axes[0].set_xticks([0, 1, 2]); axes[0].set_xticklabels(["eval()\n(1er passage)", "train()\n(2e)", "train()\n(3e)"])
axes[0].set_title("Bug 1: mismatch train/eval\n(loss instable si dropout actif)")
axes[0].set_ylabel("Val loss")

axes[1].plot(tr2, label="train loss (saine)")
axes[1].axhline(y=math.log(n_classes), color="red", linestyle="--", label="hasard (ln n_classes)")
axes[1].set_title(f"Bug 2: loss OK, mais acc(val,decale)={val_acc2*100:.0f}% < hasard={chance*100:.0f}%")
axes[1].set_xlabel("Epoch"); axes[1].legend()

axes[2].plot(tr3, label="train loss (LR=0.5)")
axes[2].axhline(y=math.log(n_classes), color="red", linestyle="--", label="ln(n_classes)")
axes[2].set_title("Bug 3: loss plafonne pres du hasard")
axes[2].set_xlabel("Epoch"); axes[2].legend()

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase4_three_bugs.png"), dpi=110)
print("\nFigure sauvee: figures/phase4_three_bugs.png")
