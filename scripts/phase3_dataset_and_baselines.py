"""Phase 3 - Construction du dataset + modele PyTorch + baseline sklearn + dummy."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_raw, FIGURES_DIR

torch.manual_seed(0)
np.random.seed(0)

df = load_raw(verbose=False)
n_before = len(df)

# --- Regles de nettoyage documentees ---
# 1. On droppe les lignes sans shape (null) : 2922 lignes, aucune cible possible.
# 2. On droppe 'unknown' et 'other' : categories "je ne sais pas / poubelle",
#    pas de vraie information de forme, bruiteraient l'apprentissage.
# 3. Doublons semantiques fusionnes : 'round' -> 'circle' (synonyme evident,
#    seulement 2 lignes) ; 'changed' -> 'changing' (variante grammaticale, 1 ligne).
# 4. On droppe aussi les lignes sans commentaire exploitable (texte vide/NaN).
df = df.dropna(subset=["shape"]).copy()
df = df[~df["shape"].isin(["unknown", "other"])]
df["shape"] = df["shape"].replace({"round": "circle", "changed": "changing"})
df["comments"] = df["comments"].astype(str)
df = df[df["comments"].str.strip().str.len() > 0]
df = df[df["comments"] != "nan"]

# 5. On droppe les classes trop rares pour permettre un split stratifie
#    train/val (< 5 exemples) : delta(8), crescent(2), pyramid(1), flare(1),
#    hexagon(1), dome(1). Elles seraient de toute facon inapprenables avec si
#    peu d'exemples ; on les documente plutot que de planter silencieusement.
counts = df["shape"].value_counts()
rare_classes = counts[counts < 5].index.tolist()
print(f"Classes trop rares (<5 exemples), exclues: {rare_classes}")
df = df[~df["shape"].isin(rare_classes)]

n_after_clean = len(df)
n_classes = df["shape"].nunique()
print(f"Lignes avant nettoyage: {n_before}")
print(f"Lignes apres nettoyage (shape valide + commentaire non vide): {n_after_clean}")
print(f"Nombre de classes retenues: {n_classes}")
print(df["shape"].value_counts())

# --- Sous-echantillonnage pour tourner vite sur CPU ---
# On garde au plus 400 exemples par classe (stratifie), tirage aleatoire fixe,
# pour limiter le temps d'entrainement tout en gardant toutes les classes
# representees. Documente ici: dataset complet = 73k lignes, sous-echantillon
# retenu = quelques milliers, largement suffisant pour comparer les 3 methodes.
MAX_PER_CLASS = 400
parts = [g.sample(min(len(g), MAX_PER_CLASS), random_state=0) for _, g in df.groupby("shape")]
df_sub = pd.concat(parts, ignore_index=True)
print(f"\nApres sous-echantillonnage (max {MAX_PER_CLASS}/classe): {len(df_sub)} lignes")

classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
X_text = df_sub["comments"].tolist()
y = df_sub["shape"].map(label_to_idx).values

X_train_text, X_val_text, y_train, y_val = train_test_split(
    X_text, y, test_size=0.2, random_state=0, stratify=y
)
print(f"Train: {len(X_train_text)}  Val: {len(X_val_text)}  Classes: {len(classes)}")

# ============ Baseline dummy (classe majoritaire) ============
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(X_train_text, y_train)
dummy_acc = accuracy_score(y_val, dummy.predict(X_val_text))

# ============ Baseline sklearn: TF-IDF + LogisticRegression ============
vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
Xtr_tfidf = vec.fit_transform(X_train_text)
Xval_tfidf = vec.transform(X_val_text)
logreg = LogisticRegression(max_iter=1000, C=1.0)
logreg.fit(Xtr_tfidf, y_train)
logreg_preds = logreg.predict(Xval_tfidf)
logreg_acc = accuracy_score(y_val, logreg_preds)
logreg_f1 = f1_score(y_val, logreg_preds, average="macro")

# ============ Modele PyTorch: bag-of-embeddings + MLP (meme archi que Phase 2) ============
# Vocabulaire construit sur le train uniquement (evite fuite train->val)
vocab = {}
for t in X_train_text:
    for w in t.lower().split():
        if w not in vocab:
            vocab[w] = len(vocab)
PAD = len(vocab)
MAX_LEN = 24

def encode(text):
    ids = [vocab[w] for w in text.lower().split() if w in vocab][:MAX_LEN]
    ids += [PAD] * (MAX_LEN - len(ids))
    return ids

Xtr_ids = torch.tensor([encode(t) for t in X_train_text])
Xval_ids = torch.tensor([encode(t) for t in X_val_text])
ytr_t = torch.tensor(y_train, dtype=torch.long)
yval_t = torch.tensor(y_val, dtype=torch.long)


class BagOfEmbeddingsMLP(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=vocab_size)
        self.mlp = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, n_classes))

    def forward(self, x):
        e = self.emb(x)
        mask = (x != PAD).unsqueeze(-1).float()
        pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.mlp(pooled)


model = BagOfEmbeddingsMLP(len(vocab), emb_dim=32, n_classes=len(classes))
opt = torch.optim.Adam(model.parameters(), lr=0.002)
crit = nn.CrossEntropyLoss()

EPOCHS = 25
BATCH = 64
train_losses, val_losses = [], []
n_train = len(Xtr_ids)
for epoch in range(EPOCHS):
    model.train()
    perm = torch.randperm(n_train)
    ep_loss = 0.0
    for i in range(0, n_train, BATCH):
        idx = perm[i:i + BATCH]
        opt.zero_grad()
        out = model(Xtr_ids[idx])
        loss = crit(out, ytr_t[idx])
        loss.backward()
        opt.step()
        ep_loss += loss.item() * len(idx)
    train_losses.append(ep_loss / n_train)
    model.eval()
    with torch.no_grad():
        val_out = model(Xval_ids)
        val_loss = crit(val_out, yval_t).item()
    val_losses.append(val_loss)

model.eval()
with torch.no_grad():
    val_preds = model(Xval_ids).argmax(1)
torch_acc = (val_preds == yval_t).float().mean().item()
torch_f1 = f1_score(yval_t.numpy(), val_preds.numpy(), average="macro")

print("\n=== SCORES (val set, meme split, memes classes) ===")
print(f"Dummy (classe majoritaire): acc={dummy_acc:.4f}")
print(f"LogisticRegression + TF-IDF: acc={logreg_acc:.4f}  f1_macro={logreg_f1:.4f}")
print(f"PyTorch bag-of-embeddings+MLP: acc={torch_acc:.4f}  f1_macro={torch_f1:.4f}")

plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="train loss")
plt.plot(val_losses, label="val loss")
plt.xlabel("Epoch"); plt.ylabel("CrossEntropy loss")
plt.title("Phase 3 - Courbes train/val (modele PyTorch)")
plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase3_loss_curves.png"), dpi=110)
plt.close()

# Sauvegarde des artefacts pour les phases suivantes
os.makedirs("models", exist_ok=True)
torch.save({"model_state": model.state_dict(), "vocab": vocab, "classes": classes,
            "max_len": MAX_LEN, "pad": PAD}, "models/phase3_model.pt")

summary = dict(n_before=n_before, n_after_clean=n_after_clean, n_classes=n_classes,
               n_subsample=len(df_sub), n_train=len(X_train_text), n_val=len(X_val_text),
               dummy_acc=dummy_acc, logreg_acc=logreg_acc, logreg_f1=logreg_f1,
               torch_acc=torch_acc, torch_f1=torch_f1)
with open(os.path.join(FIGURES_DIR, "phase3_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print("\nResume:", summary)
print("Figure: figures/phase3_loss_curves.png")
