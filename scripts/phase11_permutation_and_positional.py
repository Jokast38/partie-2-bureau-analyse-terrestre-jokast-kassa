"""Phase 11 - Prouver l'equivariance a la permutation de l'attention, puis
ajouter un encodage positionnel (sans toucher au mecanisme d'attention)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIGURES_DIR

torch.manual_seed(0)

comment = "the object was silent and it moved slowly then it vanished behind the trees"
tokens = comment.split()
T = len(tokens)
D = 16

vocab = {w: i for i, w in enumerate(sorted(set(tokens)))}
emb_table = torch.randn(len(vocab), D)
X = torch.stack([emb_table[vocab[w]] for w in tokens])

Wq, bq = torch.randn(D, D) * 0.1, torch.zeros(D)
Wk, bk = torch.randn(D, D) * 0.1, torch.zeros(D)
Wv, bv = torch.randn(D, D) * 0.1, torch.zeros(D)


def linear(x, W, b):
    return x @ W.T + b


def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def attention(x):
    Q = linear(x, Wq, bq); K = linear(x, Wk, bk); V = linear(x, Wv, bv)
    scores = (Q @ K.T) / math.sqrt(D)
    attn = softmax(scores, dim=-1)
    return attn @ V, attn


# ---------- 1) Equivariance a la permutation SANS encodage positionnel ----------
out_orig, attn_orig = attention(X)

perm = torch.randperm(T)
X_shuffled = X[perm]
out_shuffled, attn_shuffled = attention(X_shuffled)

# "Sortie juste reordonnee" : on desapplique la permutation sur la sortie melangee
# et on compare a la sortie originale
inv_perm = torch.argsort(perm)
out_shuffled_unpermuted = out_shuffled[inv_perm]
diff_no_pos = (out_orig - out_shuffled_unpermuted).abs().max().item()
print(f"SANS encodage positionnel: diff max apres permutation+depermutation = {diff_no_pos:.8f} "
      f"(doit etre ~0 -> attention EQUIVARIANTE a la permutation)")

# ---------- 2) Encodage positionnel sinusoidal, ajoute AVANT l'attention ----------
def sinusoidal_positional_encoding(T, D):
    pe = torch.zeros(T, D)
    position = torch.arange(0, T).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, D, 2).float() * (-math.log(10000.0) / D))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


pos_enc = sinusoidal_positional_encoding(T, D)
X_pos = X + pos_enc
out_pos_orig, attn_pos_orig = attention(X_pos)

X_shuffled_pos = X[perm] + pos_enc  # meme encodage positionnel base sur la POSITION dans la sequence
out_pos_shuffled, attn_pos_shuffled = attention(X_shuffled_pos)
out_pos_shuffled_unpermuted = out_pos_shuffled[inv_perm]
diff_with_pos = (out_pos_orig - out_pos_shuffled_unpermuted).abs().max().item()
print(f"AVEC encodage positionnel: diff max apres permutation+depermutation = {diff_with_pos:.8f} "
      f"(doit devenir NON-nul -> la position compte maintenant)")

print(f"\nResume: sensibilite a la permutation {diff_no_pos:.6f} -> {diff_with_pos:.6f} "
      f"(0 -> non-nul, {'confirme' if diff_with_pos > 1e-4 > diff_no_pos else 'A VERIFIER'})")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
im0 = axes[0].imshow(attn_orig.detach().numpy(), cmap="viridis")
axes[0].set_xticks(range(T)); axes[0].set_xticklabels(tokens, rotation=60, ha="right", fontsize=7)
axes[0].set_yticks(range(T)); axes[0].set_yticklabels(tokens, fontsize=7)
axes[0].set_title("Sans encodage positionnel")
plt.colorbar(im0, ax=axes[0], fraction=0.046)

im1 = axes[1].imshow(attn_pos_orig.detach().numpy(), cmap="viridis")
axes[1].set_xticks(range(T)); axes[1].set_xticklabels(tokens, rotation=60, ha="right", fontsize=7)
axes[1].set_yticks(range(T)); axes[1].set_yticklabels(tokens, fontsize=7)
axes[1].set_title("Avec encodage positionnel sinusoidal")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase11_positional_encoding.png"), dpi=110)
print("\nFigure sauvee: figures/phase11_positional_encoding.png")
