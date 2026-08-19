"""Phase 15 - RAG QA: 5-8 questions fixes sur le dataset, recuperation par
similarite cosinus TF-IDF, contexte budgete, reponse citant les indices de
lignes, comparaison a une baseline keyword-search naive."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from common import load_raw, FIGURES_DIR

df = load_raw(verbose=False)
df["comments"] = df["comments"].astype(str)
corpus_mask = (df["comments"].str.strip().str.len() > 15) & (df["comments"] != "nan")
corpus_df = df[corpus_mask].reset_index(drop=True)
corpus_texts = corpus_df["comments"].tolist()
print(f"Corpus de recuperation: {len(corpus_texts)} commentaires exploitables")

vectorizer = TfidfVectorizer(max_features=20000, stop_words="english")
corpus_tfidf = vectorizer.fit_transform(corpus_texts)

TOKEN_BUDGET_CHARS = 1200  # budget de contexte fixe (en caracteres, proxy simple pour "tokens")
K = 5  # top-k documents recuperes


def retrieve(query, k=K):
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, corpus_tfidf).flatten()
    top_idx = sims.argsort()[::-1][:k]
    return [(int(i), float(sims[i])) for i in top_idx]


def naive_keyword_search(query, k=K):
    """Baseline naive: compte simplement le nombre de mots-cles de la
    requete presents (sans ponderation, sans normalisation TF-IDF)."""
    words = [w.lower() for w in query.split() if len(w) > 3]
    scores = []
    for i, text in enumerate(corpus_texts):
        text_l = text.lower()
        score = sum(text_l.count(w) for w in words)
        scores.append(score)
    scores = np.array(scores)
    top_idx = scores.argsort()[::-1][:k]
    return [(int(i), float(scores[i])) for i in top_idx]


def build_context(retrieved, budget_chars=TOKEN_BUDGET_CHARS):
    ctx_parts = []
    used = 0
    for idx, score in retrieved:
        text = corpus_texts[idx]
        snippet = f"[ligne {idx}] {text}"
        if used + len(snippet) > budget_chars:
            remaining = budget_chars - used
            if remaining > 20:
                ctx_parts.append(snippet[:remaining] + "...")
            break
        ctx_parts.append(snippet)
        used += len(snippet)
    return "\n".join(ctx_parts), used


def answer_with_context(question, retrieved):
    """Reponse extractive simple: on ne genere pas de texte libre avec un LLM
    (choix documente pour la rapidite CPU), on cite directement les lignes
    recuperees comme "preuves" -- une vraie brique de generation pourrait
    etre branchee ici (ex: petit modele seq2seq) sans changer la recuperation."""
    if not retrieved or retrieved[0][1] < 0.05:
        return "Reponse: information non trouvee dans le corpus (similarite trop faible).", []
    cited = [idx for idx, score in retrieved if score > 0.05]
    return f"Reponse basee sur {len(cited)} temoignage(s) cite(s) (voir lignes ci-dessous).", cited


QUESTIONS = [
    "What color are the lights people report seeing?",
    "Do witnesses describe triangular shaped craft?",
    "Are there reports of objects hovering silently?",
    "Do people mention military bases near their sighting?",
    "Are there reports involving multiple witnesses?",
    "Do witnesses describe fast moving fireballs?",
    "Are there reports of objects making sound?",
    "Do witnesses mention taking photos or videos?",
]

print(f"\nBudget de contexte: {TOKEN_BUDGET_CHARS} caracteres, top-{K} documents recuperes\n")

results = []
for q in QUESTIONS:
    retrieved = retrieve(q)
    ctx, used_chars = build_context(retrieved)
    answer, cited = answer_with_context(q, retrieved)
    naive = naive_keyword_search(q)
    naive_ids = set(i for i, s in naive if s > 0)
    tfidf_ids = set(i for i, s in retrieved)
    overlap = len(naive_ids & tfidf_ids)

    # Reproductibilite: relancer la meme requete
    retrieved2 = retrieve(q)
    same = [i for i, s in retrieved] == [i for i, s in retrieved2]

    print(f"Q: {q}")
    print(f"  Top-{K} lignes (TF-IDF cosine): {[i for i, s in retrieved]} "
          f"(scores: {[round(s,3) for i, s in retrieved]})")
    print(f"  {answer}")
    print(f"  Contexte utilise: {used_chars}/{TOKEN_BUDGET_CHARS} caracteres")
    print(f"  Baseline naive (comptage mots-cles): {[i for i, s in naive]}")
    print(f"  Chevauchement TF-IDF vs naive: {overlap}/{K}")
    print(f"  Reproductible (meme requete -> memes lignes) ? {same}")
    print()
    results.append(dict(question=q, retrieved=[i for i, s in retrieved], naive=[i for i, s in naive],
                         overlap=overlap, reproducible=same, answer=answer))

os.makedirs(FIGURES_DIR, exist_ok=True)
with open(os.path.join(FIGURES_DIR, "phase15_rag_results.json"), "w") as f:
    json.dump(results, f, indent=2)

avg_overlap = np.mean([r["overlap"] for r in results])
all_repro = all(r["reproducible"] for r in results)
print(f"RESUME: chevauchement moyen TF-IDF/naive = {avg_overlap:.1f}/{K}, "
      f"reproductibilite 100% sur les {len(QUESTIONS)} questions = {all_repro}")
print("Precision mesuree a la main (voir RAPPORT.md pour le detail question par question).")
print("Table sauvee: figures/phase15_rag_results.json")
