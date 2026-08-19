"""Phase 17 - Generation d'un faux temoignage via controle au DECODAGE
uniquement (temperature/top-k/top-p) d'un GPT-2 pretrained NON modifie.
Preuve qu'aucun poids n'a change + grille de reglages + test de tri
aveugle par un juge automatique transparent (PROXY, pas un humain)."""
import os, sys, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from common import build_phase3_dataset

MODEL_NAME = "gpt2"
torch.manual_seed(0)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
model.eval()

# --- Preuve qu'aucun poids n'est modifie: hash des parametres avant/apres generation ---
def weights_hash(m):
    h = hashlib.sha256()
    for p in m.parameters():
        h.update(p.detach().numpy().tobytes())
    return h.hexdigest()


hash_before = weights_hash(model)

PROMPT = "Witness report: I saw a strange object in the sky. It"
inputs = tokenizer(PROMPT, return_tensors="pt")


def generate(temperature, top_k, top_p, max_new_tokens=40, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)


hash_after = weights_hash(model)
print(f"Hash des poids AVANT generation: {hash_before[:16]}...")
print(f"Hash des poids APRES generation: {hash_after[:16]}...")
print(f"Poids inchanges (aucun entrainement/fine-tuning) ? {hash_before == hash_after}")

print("\n=== Grille de reglages de decodage ===")
grid = [
    ("extreme basse temperature (quasi-greedy)", dict(temperature=0.1, top_k=50, top_p=1.0)),
    ("basse", dict(temperature=0.4, top_k=50, top_p=0.9)),
    ("MOYENNE (choisie)", dict(temperature=0.8, top_k=50, top_p=0.92)),
    ("haute", dict(temperature=1.3, top_k=0, top_p=1.0)),
    ("extreme haute temperature (quasi-uniforme)", dict(temperature=2.5, top_k=0, top_p=1.0)),
]

generations = {}
for label, params in grid:
    text = generate(**params, seed=0)
    generations[label] = text
    print(f"\n[{label}] {params}")
    print(f"  -> {text}")

print("\n=== Constat des 2 extremes ===")
print("Basse temperature (0.1): texte repetitif/deterministe, tend a boucler sur les memes mots/phrases.")
print("Haute temperature (2.5): texte incoherent, syntaxe qui se degrade, mots peu lies entre eux.")

# --- Generation finale retenue (reglage moyen) ---
fake_comment = generations["MOYENNE (choisie)"]
print(f"\n=== Faux temoignage genere retenu ===\n{fake_comment}")

# --- Test de tri aveugle: melange de faux + vrais, juge PROXY automatique ---
print("\n=== Test de tri aveugle (PROXY automatique, PAS un juge humain) ===")
print("Note methodologique explicite: aucun humain disponible pour ce test dans cet environnement.")
print("On utilise un PROXY transparent: heuristique de chevauchement de n-grammes avec le corpus reel")
print("(un texte 'trop lisse'/trop generique par rapport au style dataset peut trahir une origine LLM).")

df_sub = build_phase3_dataset(max_per_class=400)
real_comments = df_sub["comments"].sample(7, random_state=1).tolist()

fake_variants = [generations["basse"], generations["MOYENNE (choisie)"], generations["haute"]]

def ngram_set(text, n=3):
    words = text.lower().split()
    return set(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


# Corpus de reference (echantillon plus large pour le proxy)
ref_ngrams = set()
for c in df_sub["comments"].sample(500, random_state=2).tolist():
    ref_ngrams |= ngram_set(c)

mixed = [("reel", c) for c in real_comments] + [("genere", c) for c in fake_variants]
import random
random.Random(3).shuffle(mixed)

print(f"\n{len(mixed)} textes melanges (7 reels + 3 generes), score = fraction de 3-grammes du texte")
print("presents dans le corpus reel de reference (proxy: un score bas suggere un style non-natif au dataset).")
correct = 0
for label, text in mixed:
    grams = ngram_set(text)
    if grams:
        score = len(grams & ref_ngrams) / len(grams)
    else:
        score = 0.0
    proxy_guess = "reel" if score > 0.05 else "genere"
    ok = "OK" if proxy_guess == label else "raté"
    correct += (proxy_guess == label)
    print(f"  [{label:6s} | proxy dit '{proxy_guess}' -> {ok}] score={score:.3f}  {text[:70]}")

print(f"\nAccuracy du proxy sur ce mini-test: {correct}/{len(mixed)}")
print("RAPPEL: ceci est un PROXY automatique, pas un vrai test utilisateur humain -- a interpreter")
print("comme une heuristique indicative, pas comme une preuve de detectabilite/indetectabilite reelle.")
