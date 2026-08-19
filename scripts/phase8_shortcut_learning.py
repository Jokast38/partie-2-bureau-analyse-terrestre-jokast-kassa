"""Phase 8 - Detecter et corriger un raccourci d'apprentissage (le mot de la
forme apparait litteralement dans le commentaire)."""
import os, sys, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from common import build_phase3_dataset, FIGURES_DIR

torch.manual_seed(0)

df_sub = build_phase3_dataset()

# --- Mesure du raccourci (shortcut) avant toute correction ---
def contains_shape_word(row):
    return row["shape"].lower() in row["comments"].lower()

flags = df_sub.apply(contains_shape_word, axis=1)
pct_overall = flags.mean() * 100
print(f"Pourcentage global de commentaires contenant litteralement le mot de la forme: {pct_overall:.1f}%")
for s in ["light", "triangle", "circle"]:
    sub = df_sub[df_sub["shape"] == s]
    pct = sub["comments"].str.lower().str.contains(re.escape(s)).mean() * 100
    print(f"  {s}: {pct:.1f}% (n={len(sub)})")

# --- Liste de mots interdits: toutes les valeurs de shape retenues + variantes evidentes ---
FORBIDDEN = sorted(set(df_sub["shape"].str.lower().tolist()) | {
    "lights", "triangles", "circles", "circular", "spheres", "spherical",
    "disks", "discs", "disc", "fireballs", "cigars", "diamonds", "ovals",
    "rectangles", "cylinders", "cones", "crosses", "eggs", "chevrons",
    "teardrops", "flashes", "formations", "changings",
})


# Premiere tentative (documentee comme un echec initial): un masquage par
# \bmot\b (frontieres de mot strictes) laissait passer 132 lignes contenant
# encore le mot de la forme, a cause de variantes morphologiques que \b ne
# capture pas : "coned", "coneshape", "circled", "2Chevron" (chiffre colle
# au mot, \b ne coupe pas entre chiffre et lettre), et des mots non-anglais
# ("CIGARRO" en espagnol). Correction: on bascule sur un masquage par RADICAL
# (les 4 premiers caracteres du mot, sans exiger de frontiere stricte), plus
# agressif mais qui couvre ces variantes.
STEMS = sorted({w[:4] for w in FORBIDDEN if len(w) >= 4} | {w for w in FORBIDDEN if len(w) < 4})


def strip_forbidden(text):
    out = text
    for stem in STEMS:
        out = re.sub(rf"{re.escape(stem)}\w*", "[MASK]", out, flags=re.IGNORECASE)
    return out


df_sub["comments_stripped"] = df_sub["comments"].apply(strip_forbidden)

# Verification code: 0 mot interdit restant
remaining = df_sub.apply(lambda r: r["shape"].lower() in r["comments_stripped"].lower(), axis=1).sum()
print(f"\nApres suppression, nombre de commentaires contenant encore le mot de la forme: {remaining} (doit etre 0)")
assert remaining == 0, "La liste FORBIDDEN ne couvre pas tous les cas -> a completer"

# --- Split, encodage, modele identique a la Phase 3 ---
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
y = df_sub["shape"].map(label_to_idx).values
MAX_LEN = 24


def make_split_and_train(text_col):
    X_text = df_sub[text_col].tolist()
    X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
    vocab = {}
    for t in X_train_text:
        for w in t.lower().split():
            vocab.setdefault(w, len(vocab))
    PAD = len(vocab)

    def encode(t):
        ids = [vocab[w] for w in t.lower().split() if w in vocab][:MAX_LEN]
        return ids + [PAD] * (MAX_LEN - len(ids))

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

        def forward(self, x):
            e = self.emb(x)
            mask = (x != self.pad).unsqueeze(-1).float()
            pooled = (e * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.mlp(pooled)

    torch.manual_seed(0)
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
        preds = model(Xval).argmax(1)
    acc = (preds == yval).float().mean().item()
    f1 = f1_score(yval.numpy(), preds.numpy(), average="macro")
    per_class = {}
    for cname in ["light", "triangle", "circle"]:
        if cname in label_to_idx:
            ci = label_to_idx[cname]
            mask_c = (yval == ci)
            if mask_c.sum() > 0:
                per_class[cname] = (preds[mask_c] == yval[mask_c]).float().mean().item()
    return acc, f1, per_class


print("\n=== AVANT correction (mot de la forme visible dans le texte) ===")
acc_before, f1_before, pc_before = make_split_and_train("comments")
print(f"acc={acc_before*100:.1f}%  f1_macro={f1_before*100:.1f}%")
print(f"  per-classe: {pc_before}")

print("\n=== APRES correction (mot de la forme masque, train ET eval) ===")
acc_after, f1_after, pc_after = make_split_and_train("comments_stripped")
print(f"acc={acc_after*100:.1f}%  f1_macro={f1_after*100:.1f}%")
print(f"  per-classe: {pc_after}")

print("\nRESUME:")
print(f"  Overall: {acc_before*100:.1f}% -> {acc_after*100:.1f}% (chute de {(acc_before-acc_after)*100:.1f} points)")
for cname in ["light", "triangle", "circle"]:
    b = pc_before.get(cname, float('nan')) * 100
    a = pc_after.get(cname, float('nan')) * 100
    print(f"  {cname}: {b:.1f}% -> {a:.1f}%")
print("\nInterpretation: la chute de score confirme que le modele de la Phase 3 s'appuyait en partie sur "
      "un RACCOURCI (le mot de la forme ecrit en toutes lettres dans le commentaire) plutot que sur une "
      "vraie comprehension descriptive. Le score qui reste apres masquage est le score 'honnete'.")
