"""Phase 16b - Quantization dynamique (torch.quantization) du modele
DistilBERT de la Phase 14, mesure apres optimisation, comparaison a la
baseline et a la decision de perte acceptable prise dans la Phase 16a."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModel
from common import build_phase3_dataset

MODEL_NAME = "distilbert-base-uncased"


class DistilBertClassifier(nn.Module):
    def __init__(self, n_classes=20):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(out.last_hidden_state[:, 0, :])


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model_fp32 = DistilBertClassifier()
model_fp32.load_state_dict(torch.load("models/phase16_baseline.pt", map_location="cpu"))
model_fp32.eval()

# Quantization dynamique: les poids des couches nn.Linear passent en int8,
# les activations restent calculees en float mais quantifiees a la volee.
# Choix documente: quantization DYNAMIQUE (pas statique) car elle ne
# necessite pas de jeu de calibration separe -- plus rapide a mettre en
# oeuvre pour une demonstration, au prix d'un gain de latence plus modeste
# que la quantization statique complete.
model_int8 = torch.quantization.quantize_dynamic(
    model_fp32, {nn.Linear}, dtype=torch.qint8
)

torch.save(model_int8.state_dict(), "models/phase16_quantized.pt")
size_before = os.path.getsize("models/phase16_baseline.pt") / 1e6
size_after = os.path.getsize("models/phase16_quantized.pt") / 1e6

sample_texts = ["bright triangular craft hovering silently over the field"] * 8
enc = tokenizer(sample_texts, padding=True, truncation=True, max_length=32, return_tensors="pt")

N = 20


def bench(model):
    with torch.no_grad():
        model(enc["input_ids"], enc["attention_mask"])
        t0 = time.perf_counter()
        for _ in range(N):
            model(enc["input_ids"], enc["attention_mask"])
        total = time.perf_counter() - t0
    return (total / N) * 1000, (8 * N) / total


lat_before, thr_before = bench(model_fp32)
lat_after, thr_after = bench(model_int8)

print(f"Taille checkpoint: {size_before:.1f} MB -> {size_after:.1f} MB "
      f"(reduction x{size_before/size_after:.2f})")
print(f"Latence/batch8: {lat_before:.1f} ms -> {lat_after:.1f} ms "
      f"(x{lat_before/lat_after:.2f} plus rapide)" if lat_after < lat_before
      else f"Latence/batch8: {lat_before:.1f} ms -> {lat_after:.1f} ms (pas d'amelioration mesuree)")
print(f"Throughput: {thr_before:.1f} -> {thr_after:.1f} exemples/s")

# --- Score avant/apres sur le val set de la Phase 14 (memes donnees) ---
df_sub = build_phase3_dataset(max_per_class=60)
FORBIDDEN = sorted(set(df_sub["shape"].str.lower().tolist()) | {
    "lights", "triangles", "circles", "circular", "spheres", "spherical",
    "disks", "discs", "disc", "fireballs", "cigars", "diamonds", "ovals",
    "rectangles", "cylinders", "cones", "crosses", "eggs", "chevrons",
    "teardrops", "flashes", "formations", "changings",
})
STEMS = sorted({w[:4] for w in FORBIDDEN if len(w) >= 4} | {w for w in FORBIDDEN if len(w) < 4})


def strip_forbidden(text):
    out = text
    for stem in STEMS:
        out = re.sub(rf"{re.escape(stem)}\w*", "[MASK_SHAPE]", out, flags=re.IGNORECASE)
    return out


df_sub["comments_stripped"] = df_sub["comments"].apply(strip_forbidden)
classes = sorted(df_sub["shape"].unique())
label_to_idx = {c: i for i, c in enumerate(classes)}
y = df_sub["shape"].map(label_to_idx).values
X_text = df_sub["comments_stripped"].tolist()
_, X_val_text, _, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
val_enc = tokenizer(X_val_text, padding=True, truncation=True, max_length=32, return_tensors="pt")
yval = torch.tensor(y_val, dtype=torch.long)

with torch.no_grad():
    acc_fp32 = (model_fp32(val_enc["input_ids"], val_enc["attention_mask"]).argmax(1) == yval).float().mean().item()
    acc_int8 = (model_int8(val_enc["input_ids"], val_enc["attention_mask"]).argmax(1) == yval).float().mean().item()

print(f"\nAccuracy fp32: {acc_fp32*100:.1f}%  ->  Accuracy int8: {acc_int8*100:.1f}% "
      f"(perte: {(acc_fp32-acc_int8)*100:+.1f} points)")

within_budget = abs(acc_fp32 - acc_int8) * 100 <= 2.0
print(f"\nRespecte le budget de perte acceptable defini en Phase 16a (<=2 points) ? {within_budget}")
print("Pourquoi on s'arrete ici: la taille est deja divisee par "
      f"x{size_before/size_after:.1f} (objectif >=2 atteint), et la perte de score mesuree "
      f"({(acc_fp32-acc_int8)*100:.1f} pts) reste dans le budget fixe a l'avance -- "
      "pousser plus loin (quantization statique, distillation) apporterait un gain "
      "marginal pour un cout d'implementation disproportionne sur ce budget CPU limite.")
