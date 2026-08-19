"""Phase 14 - DistilBERT (pretrained, petit, CPU-friendly) sur la tache de
l'Acte 2 (comments masques de la Phase 8), 2 regimes: tete gelee / fine-tune partiel."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel
from common import build_phase3_dataset, FIGURES_DIR

torch.manual_seed(0)
MODEL_NAME = "distilbert-base-uncased"

df_sub = build_phase3_dataset(max_per_class=60)  # sous-echantillon reduit: DistilBERT est lourd sur CPU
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
X_train_text, X_val_text, y_train, y_val = train_test_split(X_text, y, test_size=0.2, random_state=0, stratify=y)
n_classes = len(classes)
print(f"Dataset Phase 14: {len(X_train_text)} train / {len(X_val_text)} val, {n_classes} classes "
      f"(sous-echantillon reduit a 150/classe pour tourner sur CPU en temps raisonnable)")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
MAX_LEN = 32


def tokenize_batch(texts):
    return tokenizer(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")


class DistilBertClassifier(nn.Module):
    def __init__(self, n_classes, freeze_backbone=True, unfreeze_last_n=0):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(MODEL_NAME)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            if unfreeze_last_n > 0:
                # On degele seulement les N dernieres couches du transformer
                # (justification: les couches hautes portent l'information
                # la plus specifique a la tache, les couches basses des
                # features generiques de langue qu'on ne veut pas casser).
                for layer in self.backbone.transformer.layer[-unfreeze_last_n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
        hidden = self.backbone.config.hidden_size
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # token [CLS]
        return self.head(cls)


def train_regime(freeze_backbone, unfreeze_last_n, epochs, label):
    torch.manual_seed(0)
    model = DistilBertClassifier(n_classes, freeze_backbone=freeze_backbone, unfreeze_last_n=unfreeze_last_n)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=2e-4 if freeze_backbone else 2e-5)
    crit = nn.CrossEntropyLoss()

    tr_enc = tokenize_batch(X_train_text)
    val_enc = tokenize_batch(X_val_text)
    ytr = torch.tensor(y_train, dtype=torch.long)
    yval = torch.tensor(y_val, dtype=torch.long)

    n = len(X_train_text)
    batch = 16
    t0 = time.perf_counter()
    step_times = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            ts = time.perf_counter()
            opt.zero_grad()
            out = model(tr_enc["input_ids"][idx], tr_enc["attention_mask"][idx])
            loss = crit(out, ytr[idx])
            loss.backward()
            opt.step()
            step_times.append(time.perf_counter() - ts)
    wall = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        val_out = model(val_enc["input_ids"], val_enc["attention_mask"])
        preds = val_out.argmax(1)
    acc = (preds == yval).float().mean().item()
    f1 = f1_score(yval.numpy(), preds.numpy(), average="macro")
    avg_step = sum(step_times) / len(step_times)

    ckpt_path = f"models/phase14_{label}.pt"
    os.makedirs("models", exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    ckpt_size_mb = os.path.getsize(ckpt_path) / 1e6

    print(f"\n[{label}] trainable={trainable:,} / total={total:,} params "
          f"({100*trainable/total:.2f}%)")
    print(f"[{label}] wall={wall:.1f}s  avg_step={avg_step*1000:.1f}ms  "
          f"acc={acc*100:.1f}%  f1_macro={f1*100:.1f}%  checkpoint={ckpt_size_mb:.1f}MB")
    return dict(label=label, trainable=trainable, total=total, wall=wall, avg_step_ms=avg_step * 1000,
                acc=acc, f1=f1, ckpt_mb=ckpt_size_mb)


print("\n=== Regime 1: backbone GELE + petite tete lineaire ===")
r1 = train_regime(freeze_backbone=True, unfreeze_last_n=0, epochs=2, label="frozen")

print("\n=== Regime 2: fine-tune partiel (2 dernieres couches du transformer degelees) ===")
r2 = train_regime(freeze_backbone=True, unfreeze_last_n=2, epochs=2, label="partial_finetune")

print("\n=== RESUME (baseline Phase 8: acc=13.2%, PyTorch bag-of-embeddings, from scratch) ===")
for r in [r1, r2]:
    print(f"  {r['label']}: acc={r['acc']*100:.1f}% (Phase8=13.2%)  trainable={r['trainable']:,}  "
          f"step={r['avg_step_ms']:.1f}ms  ckpt={r['ckpt_mb']:.1f}MB")

best = max([r1, r2], key=lambda r: r["acc"])
print(f"\nRecommandation: le regime '{best['label']}' offre le meilleur compromis score/cout ici "
      f"({best['acc']*100:.1f}% pour {best['trainable']:,} parametres entrainables).")
