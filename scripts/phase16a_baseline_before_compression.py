"""Phase 16a - Mesurer taille/latence AVANT toute optimisation (a executer et
committer avant la Phase 16b qui quantifie)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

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
model = DistilBertClassifier()
if os.path.exists("models/phase14_frozen.pt"):
    model.load_state_dict(torch.load("models/phase14_frozen.pt", map_location="cpu"))
model.eval()

os.makedirs("models", exist_ok=True)
ckpt_path = "models/phase16_baseline.pt"
torch.save(model.state_dict(), ckpt_path)
size_mb = os.path.getsize(ckpt_path) / 1e6

sample_texts = ["bright triangular craft hovering silently over the field"] * 8
enc = tokenizer(sample_texts, padding=True, truncation=True, max_length=32, return_tensors="pt")

N = 20
with torch.no_grad():
    model(enc["input_ids"], enc["attention_mask"])  # warmup
    t0 = time.perf_counter()
    for _ in range(N):
        model(enc["input_ids"], enc["attention_mask"])
    total = time.perf_counter() - t0

latency_ms = (total / N) * 1000
throughput = (8 * N) / total  # exemples/s (batch de 8)

print(f"Taille du checkpoint (float32): {size_mb:.1f} MB")
print(f"Latence moyenne par batch de 8 (n={N}): {latency_ms:.1f} ms")
print(f"Throughput: {throughput:.1f} exemples/s")

print("\n--- DECISION ECRITE AVANT OPTIMISATION (a committer telle quelle) ---")
print("Perte de score jugee ACCEPTABLE pour la quantization dynamique: jusqu'a 2 points")
print("d'accuracy absolue (ex: 6.1% -> 4.1% resterait acceptable), car (1) le modele Phase 14")
print("etait deja proche du hasard (aucune marge de score significative a preserver), et (2) le")
print("gain vise ici est purement demonstratif (taille/latence), pas un gain de qualite du produit.")
print("On arretera l'optimisation des que la taille est divisee par >=2 OU que la perte d'accuracy")
print("depasse ce seuil de 2 points, au premier des deux evenements.")
