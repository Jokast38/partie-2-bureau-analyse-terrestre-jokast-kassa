"""Phase 2 - Test de sanite: le modele doit pouvoir memoriser 8 exemples a 100%.
Architecture: embedding (bag-of-words moyenne) + MLP. Choix justifie: pas de
GPU, corpus de commentaires courts -> un encodeur bag-of-embeddings est
largement suffisant pour un test de memorisation et sert de brique de base
pour la Phase 3 (comparable a un TF-IDF + MLP mais avec des embeddings
appris bout-en-bout)."""
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.manual_seed(0)

# 8 exemples "faciles" choisis a la main, tres distincts
examples = [
    ("bright triangle craft hovering silently over the field", "triangle"),
    ("perfectly round glowing sphere moving slowly across the sky", "sphere"),
    ("classic disk shaped object with a dome on top", "disk"),
    ("cigar shaped craft flying horizontally at high speed", "cigar"),
    ("small bright light zigzagging erratically in the night sky", "light"),
    ("fireball streaking down with an orange trail", "fireball"),
    ("diamond shaped craft with four bright lights at corners", "diamond"),
    ("oval object hovering then shooting straight up", "oval"),
]
texts = [t for t, _ in examples]
labels_str = [l for _, l in examples]
classes = sorted(set(labels_str))
label_to_idx = {c: i for i, c in enumerate(classes)}
y = torch.tensor([label_to_idx[l] for l in labels_str])

vocab = sorted(set(w for t in texts for w in t.lower().split()))
word_to_idx = {w: i for i, w in enumerate(vocab)}

def encode(text, max_len=16):
    ids = [word_to_idx[w] for w in text.lower().split() if w in word_to_idx][:max_len]
    ids += [len(vocab)] * (max_len - len(ids))  # padding index
    return ids

X = torch.tensor([encode(t) for t in texts])


class BagOfEmbeddingsMLP(nn.Module):
    def __init__(self, vocab_size, emb_dim, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, emb_dim, padding_idx=vocab_size)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 32), nn.ReLU(), nn.Linear(32, n_classes)
        )

    def forward(self, x):
        e = self.emb(x)  # (B, T, D)
        pooled = e.mean(dim=1)  # bag-of-embeddings: moyenne sur les tokens
        return self.mlp(pooled)


model = BagOfEmbeddingsMLP(len(vocab), emb_dim=16, n_classes=len(classes))
opt = torch.optim.Adam(model.parameters(), lr=0.01)
crit = nn.CrossEntropyLoss()

losses = []
n_iters = 0
for epoch in range(300):
    opt.zero_grad()
    out = model(X)
    loss = crit(out, y)
    loss.backward()
    opt.step()
    losses.append(loss.item())
    n_iters += 1
    preds = out.argmax(dim=1)
    if (preds == y).all() and loss.item() < 0.01:
        break

preds = model(X).argmax(dim=1)
acc = (preds == y).float().mean().item()
print(f"Iterations: {n_iters}")
print(f"Loss finale: {losses[-1]:.5f}")
print(f"Accuracy sur les 8 exemples: {acc*100:.1f}%")
print("\nPredictions vs verite:")
for t, true_l, p in zip(texts, labels_str, preds):
    pred_l = classes[p.item()]
    ok = "OK" if pred_l == true_l else "FAIL"
    print(f"  [{ok}] pred={pred_l:10s} vrai={true_l:10s} | {t}")

plt.figure(figsize=(7, 4))
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("Loss (CrossEntropy)")
plt.title(f"Phase 2 - Overfit sanity test (8 exemples, {n_iters} iterations, acc={acc*100:.0f}%)")
plt.tight_layout()
plt.savefig("figures/phase2_overfit_loss.png", dpi=110)
print("\nFigure sauvee: figures/phase2_overfit_loss.png")
