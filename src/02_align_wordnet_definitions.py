"""Step 2: find the best WordNet definitions for each LOD sense (the final choice is made in Step 3).

Setup:
- Candidates: the synsets of the sense's English, French and German translations, merged into
  one list via Princeton 3.0 IDs (src/utils/wordnets.py).
- Each candidate is compared with one text that combines all three translations and their
  clarifiers, e.g. "cut (reduction); Kürzung; réduction". The candidate's text is its lemmas
  and gloss, e.g. "reduction, decrease: the act of decreasing or reducing something".
  Both are embedded with embeddinggemma-2 (STS prompt) and compared by cosine similarity.
- Score = similarity + 0.02 / (1 + WordNet rank of the candidate), so that the more frequent
  sense wins near-ties.
- A sense is kept if its best score is at least THRESHOLD, with its TOP_K best candidates.
  Step 3 lets the LLM choose one of them, or none.

Out: output/multilingual_definitions.csv, one row per kept sense, with for k = 1..TOP_K:
wn_synset_k, wn_lemmas_k, wn_definition_k (Princeton gloss in English, or OdeNet gloss in German),
definition_language_k (en/de), confidence_k (the score) and wn_found_via_k (the translations whose
lookup found the synset).
"""
import os

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

try:
    from src.utils.wordnets import LANGS, POS_MAP, WordNets
except ImportError:
    from utils.wordnets import LANGS, POS_MAP, WordNets

MODEL = "google/embeddinggemma-2"
PROMPT = "STS"
FREQ_BONUS = 0.02
THRESHOLD = 0.85  # on the best candidate
TOP_K = 3


def load_senses(path="data/lod_multilingual_words.csv"):
    """One row per LOD meaning (first example), without the colloquial _EGS meanings."""
    data = pd.read_csv(path, sep="\t", keep_default_na=False)  # empty cells -> "" (not NaN)
    data["code"] = data["meaning"]
    data = data.groupby("meaning", sort=False).first().reset_index(drop=True)
    return data[~data["code"].str.endswith("_EGS")].reset_index(drop=True)


def query_text(row):
    parts = []
    for lang in LANGS:
        word, clarifier = row[f"{lang}_word"], row[f"{lang}_definition"]
        if word:
            parts.append(f"{word} ({clarifier})" if clarifier else word)
    return "; ".join(parts)


def find_candidates(senses, wns):
    rows = []
    for s in tqdm(senses.to_dict("records"), desc="WordNet lookup"):
        pos = POS_MAP.get(s["pos"])
        if pos is None:
            continue
        found = {}  # key -> {lang: rank}
        for lang in LANGS:
            for rank, key in enumerate(wns.lookup(s[f"{lang}_word"], lang, pos)):
                found.setdefault(key, {})[lang] = rank
        for key, ranks in found.items():
            rows.append({"code": s["code"], "key": key, "rank": min(ranks.values()),
                         "found_via": "|".join(l for l in LANGS if l in ranks)})
    return pd.DataFrame(rows)


def rank_candidates(senses, wns, model):
    """All candidates with their score and rank within the sense (1 = best)."""
    cands = find_candidates(senses, wns)
    info = {k: wns.describe(k) for k in tqdm(cands["key"].unique(), desc="describe")}
    cand_text = {k: f"{', '.join(v['lemmas'][:5])}: {v['gloss']}" if v["lemmas"] else v["gloss"]
                 for k, v in info.items()}
    queries = {s["code"]: query_text(s) for s in senses.to_dict("records")}

    def embed(texts):
        unique = sorted(set(texts))
        vecs = model.encode(unique, prompt_name=PROMPT, batch_size=64, normalize_embeddings=True,
                            show_progress_bar=True, convert_to_numpy=True)
        index = {t: i for i, t in enumerate(unique)}
        return vecs[[index[t] for t in texts]]

    q = embed([queries[c] for c in cands["code"]])
    d = embed([cand_text[k] for k in cands["key"]])
    cands["score"] = (q * d).sum(1) + FREQ_BONUS / (1 + cands["rank"])
    cands["k"] = cands.groupby("code")["score"].rank(ascending=False, method="first").astype(int)
    cands["gloss"] = cands["key"].map(lambda k: info[k]["gloss"])
    cands["gloss_lang"] = cands["key"].map(lambda k: info[k]["gloss_lang"])
    cands["lemmas"] = cands["key"].map(lambda k: ", ".join(info[k]["lemmas"][:5]))
    return cands


def main():
    senses = load_senses()
    wns = WordNets()
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    cands = rank_candidates(senses, wns, SentenceTransformer(MODEL, device=device))

    best = cands[cands["k"] == 1].set_index("code")["score"]
    top = cands[cands["code"].isin(best[best >= THRESHOLD].index) & (cands["k"] <= TOP_K)]
    wide = top.rename(columns={"key": "wn_synset", "lemmas": "wn_lemmas", "gloss": "wn_definition",
                               "gloss_lang": "definition_language", "score": "confidence",
                               "found_via": "wn_found_via"})
    cols = ["wn_synset", "wn_lemmas", "wn_definition", "definition_language", "confidence", "wn_found_via"]
    wide = wide.pivot(index="code", columns="k", values=cols)
    wide.columns = [f"{col}_{k}" for col, k in wide.columns]
    wide = wide[[f"{col}_{k}" for k in range(1, TOP_K + 1) for col in cols if f"{col}_{k}" in wide.columns]]

    out = senses.merge(wide.reset_index(), on="code")
    os.makedirs("output", exist_ok=True)
    out.to_csv("output/multilingual_definitions.csv", sep="\t", index=False)
    print(f"Kept {len(out)} of {len(senses)} senses (best candidate >= {THRESHOLD}), "
          f"with {len(top) / max(len(out), 1):.2f} candidates on average")


if __name__ == "__main__":
    main()
