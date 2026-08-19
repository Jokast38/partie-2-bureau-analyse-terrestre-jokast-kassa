"""Phase 10 - Self-attention mono-tete ecrite a la main (matmul, softmax,
Linear maison uniquement). AUCUN nn.MultiheadAttention / scaled_dot_product_attention."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import math
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIGURES_DIR

torch.manual_seed(0)

# Commentaire reel avec anaphore claire ("it" renvoie a "the object")
comment = "the object was silent and it moved slowly then it vanished behind the trees"
tokens = comment.split()
T = len(tokens)
D = 16  # dimension d'embedding (jouet, non entraine)

torch.manual_seed(0)
# Embeddings aleatoires (non entraines: le but est de demontrer le mecanisme,
# pas la qualite du signal). Un token = un vecteur aleatoire fixe par seed.
vocab = {w: i for i, w in enumerate(sorted(set(tokens)))}
emb_table = torch.randn(len(vocab), D)
X = torch.stack([emb_table[vocab[w]] for w in tokens])  # (T, D)


def linear_from_scratch(x, W, b):
    """Couche lineaire ecrite a la main: y = x @ W^T + b (matmul uniquement)."""
    return x @ W.T + b


def softmax_from_scratch(x, dim=-1):
    """Softmax ecrit a la main (stabilise numeriquement)."""
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


# Poids Q/K/V "a la main" (non entraines, initialisation aleatoire simple)
Wq, bq = torch.randn(D, D) * 0.1, torch.zeros(D)
Wk, bk = torch.randn(D, D) * 0.1, torch.zeros(D)
Wv, bv = torch.randn(D, D) * 0.1, torch.zeros(D)

Q = linear_from_scratch(X, Wq, bq)  # (T, D)
K = linear_from_scratch(X, Wk, bk)  # (T, D)
V = linear_from_scratch(X, Wv, bv)  # (T, D)

# Attention "a la main" : scores = Q K^T / sqrt(D), softmax, pondere V
scores = (Q @ K.T) / math.sqrt(D)  # (T, T)
attn = softmax_from_scratch(scores, dim=-1)  # (T, T), chaque ligne somme a 1
output = attn @ V  # (T, D)

# --- Validations ---
row_sums = attn.sum(dim=-1)
print(f"Sommes des lignes de la matrice d'attention (doivent etre ~1): "
      f"min={row_sums.min().item():.6f} max={row_sums.max().item():.6f}")
assert torch.allclose(row_sums, torch.ones(T), atol=1e-5), "Les lignes ne somment pas a 1 !"
print(f"Forme de la sortie: {tuple(output.shape)} (doit matcher l'entree {tuple(X.shape)})")
assert output.shape == X.shape

it_positions = [i for i, w in enumerate(tokens) if w == "it"]
print(f"\nPositions du mot 'it': {it_positions} -> tokens: {[tokens[i] for i in it_positions]}")
for pos in it_positions:
    top_attended = attn[pos].argmax().item()
    print(f"  'it' (position {pos}) preste le plus d'attention a: "
          f"'{tokens[top_attended]}' (position {top_attended}, poids={attn[pos, top_attended]:.3f})")

# --- Figure: matrice d'attention labellisee ---
plt.figure(figsize=(8, 7))
plt.imshow(attn.detach().numpy(), cmap="viridis")
plt.xticks(range(T), tokens, rotation=60, ha="right")
plt.yticks(range(T), tokens)
plt.colorbar(label="Poids d'attention")
plt.title("Phase 10 - Matrice d'attention mono-tete (non entrainee)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase10_attention_matrix.png"), dpi=110)
print("\nFigure sauvee: figures/phase10_attention_matrix.png")
