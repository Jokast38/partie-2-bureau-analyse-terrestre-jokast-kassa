"""Phase 12 - Chronometrer l'attention maison a differentes longueurs et
verifier le passage a l'echelle quadratique."""
import os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import FIGURES_DIR

torch.manual_seed(0)
D = 32


def linear(x, W, b):
    return x @ W.T + b


def softmax(x, dim=-1):
    x = x - x.max(dim=dim, keepdim=True).values
    e = torch.exp(x)
    return e / e.sum(dim=dim, keepdim=True)


def attention(x, Wq, bq, Wk, bk, Wv, bv):
    Q = linear(x, Wq, bq); K = linear(x, Wk, bk); V = linear(x, Wv, bv)
    scores = (Q @ K.T) / math.sqrt(D)
    attn = softmax(scores, dim=-1)
    return attn @ V


lengths = [32, 64, 128, 256, 512]
N_RUNS = 7
results = []
for T in lengths:
    Wq, bq = torch.randn(D, D) * 0.1, torch.zeros(D)
    Wk, bk = torch.randn(D, D) * 0.1, torch.zeros(D)
    Wv, bv = torch.randn(D, D) * 0.1, torch.zeros(D)
    X = torch.randn(T, D)
    times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        attention(X, Wq, bq, Wk, bk, Wv, bv)
        times.append(time.perf_counter() - t0)
    med = float(np.median(times))
    matrix_size = T * T
    results.append((T, matrix_size, med))
    print(f"T={T:4d}  taille matrice attn={matrix_size:7d}  temps median (n={N_RUNS})={med*1000:.3f} ms")

Ts = np.array([r[0] for r in results])
times_ms = np.array([r[2] for r in results]) * 1000

# Verification du passage a l'echelle quadratique: on ajuste log(temps) ~ a*log(T)+b
log_T = np.log(Ts)
log_time = np.log(times_ms)
a, b = np.polyfit(log_T, log_time, 1)
print(f"\nAjustement log-log: temps ~ T^{a:.2f} (exposant attendu ~2 pour un passage a l'echelle quadratique)")

ratio_512_256 = times_ms[-1] / times_ms[-2]
print(f"Ratio temps(512)/temps(256) = {ratio_512_256:.2f} (attendu ~4 si quadratique en T, "
      f"car (512/256)^2 = 4)")

threshold_note = "Au-dela de quelques milliers de tokens, le temps ET la memoire (O(T^2)) deviennent " \
                  "rapidement impraticables sur CPU pour un usage interactif (>1s par forward pass)."
print(threshold_note)

plt.figure(figsize=(7, 5))
plt.plot(Ts, times_ms, marker="o", label="Temps mesure (median, n=7)")
# courbe theorique T^2 normalisee au premier point
theo = times_ms[0] * (Ts / Ts[0]) ** 2
plt.plot(Ts, theo, linestyle="--", color="gray", label="Reference O(T^2)")
plt.xlabel("Longueur de sequence T")
plt.ylabel("Temps (ms)")
plt.title(f"Phase 12 - Temps d'attention vs longueur (exposant mesure={a:.2f})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase12_timing.png"), dpi=110)
print("\nFigure sauvee: figures/phase12_timing.png")
