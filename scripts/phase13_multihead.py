"""Phase 13 - Attention a 2 tetes (Q/K/V independants par tete, concat +
recombinaison), avec mesure quantitative de desaccord entre tetes."""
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


def linear(x, W, b):
    return x @ W.T + b


def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def one_head_attention(x, Wq, bq, Wk, bk, Wv, bv):
    Q = linear(x, Wq, bq); K = linear(x, Wk, bk); V = linear(x, Wv, bv)
    scores = (Q @ K.T) / math.sqrt(Wq.shape[0])
    attn = softmax(scores, dim=-1)
    return attn @ V, attn


def make_head_weights(D, seed):
    g = torch.Generator().manual_seed(seed)
    Wq = torch.randn(D, D, generator=g) * 0.1
    Wk = torch.randn(D, D, generator=g) * 0.1
    Wv = torch.randn(D, D, generator=g) * 0.1
    b = torch.zeros(D)
    return Wq, b, Wk, b, Wv, b


def disagreement(attn1, attn2):
    """Mesure de desaccord entre 2 matrices d'attention: distance L1 moyenne
    par ligne (chaque ligne est une distribution de probabilite -> distance
    de variation totale, bornee entre 0 et 1, facile a interpreter)."""
    return (attn1 - attn2).abs().sum(dim=-1).mean().item() / 2  # /2 = total variation distance


# ---------- 2 tetes independantes (poids differents) ----------
Wq1, bq1, Wk1, bk1, Wv1, bv1 = make_head_weights(D, seed=1)
Wq2, bq2, Wk2, bk2, Wv2, bv2 = make_head_weights(D, seed=2)

out1, attn1 = one_head_attention(X, Wq1, bq1, Wk1, bk1, Wv1, bv1)
out2, attn2 = one_head_attention(X, Wq2, bq2, Wk2, bk2, Wv2, bv2)

# Concat + recombinaison lineaire (comme un vrai multi-head attention)
Wo = torch.randn(D, 2 * D) * 0.1
concat = torch.cat([out1, out2], dim=-1)  # (T, 2D)
output_multihead = concat @ Wo.T  # (T, D)
print(f"Sortie multi-tete: forme {tuple(output_multihead.shape)}")

disagree_2heads = disagreement(attn1, attn2)
print(f"\nDesaccord quantitatif entre les 2 tetes (distance de variation totale, "
      f"0=identiques, 1=disjointes): {disagree_2heads:.4f}")

# ---------- Cas de controle: 2 tetes avec la MEME initialisation ----------
Wq1c, bq1c, Wk1c, bk1c, Wv1c, bv1c = make_head_weights(D, seed=42)
Wq2c, bq2c, Wk2c, bk2c, Wv2c, bv2c = make_head_weights(D, seed=42)  # meme seed !
out1c, attn1c = one_head_attention(X, Wq1c, bq1c, Wk1c, bk1c, Wv1c, bv1c)
out2c, attn2c = one_head_attention(X, Wq2c, bq2c, Wk2c, bk2c, Wv2c, bv2c)
disagree_control = disagreement(attn1c, attn2c)
print(f"Desaccord de controle (2 tetes IDENTIQUEMENT initialisees): {disagree_control:.6f} "
      f"(doit etre ~0 -> valide la metrique)")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
im0 = axes[0].imshow(attn1.detach().numpy(), cmap="viridis")
axes[0].set_xticks(range(T)); axes[0].set_xticklabels(tokens, rotation=60, ha="right", fontsize=7)
axes[0].set_yticks(range(T)); axes[0].set_yticklabels(tokens, fontsize=7)
axes[0].set_title("Tete 1")
plt.colorbar(im0, ax=axes[0], fraction=0.046)

im1 = axes[1].imshow(attn2.detach().numpy(), cmap="viridis")
axes[1].set_xticks(range(T)); axes[1].set_xticklabels(tokens, rotation=60, ha="right", fontsize=7)
axes[1].set_yticks(range(T)); axes[1].set_yticklabels(tokens, fontsize=7)
axes[1].set_title("Tete 2")
plt.colorbar(im1, ax=axes[1], fraction=0.046)

fig.suptitle(f"Phase 13 - Desaccord entre tetes = {disagree_2heads:.3f} (controle: {disagree_control:.4f})")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase13_multihead.png"), dpi=110)
print("\nFigure sauvee: figures/phase13_multihead.png")
