"""Experiment: does the model invent definitions for words that do not exist?

Made-up words that look Luxembourgish (nonce words) are generated with a character
trigram model trained on LOD lemmas, separately per part of speech. A candidate is kept
only if it is not in the LOD vocabulary (lemmas, inflected forms, words of the example
sentences), not a German or English WordNet lemma, and contains no real Luxembourgish
word of 5 or more letters, nor a German or English one (so that it cannot be understood as a
compound of, or derived from, real words).
The same number of real LOD words (same parts of speech) serves as control.

The first run only writes the word list to output/experiments/nonce_words.csv and stops; later
runs reuse it and query the model:
check it by hand (the column closest_real_word helps) and delete rows that are real words
or obvious variants of one; they are then left out.

Each word is glossed in two conditions, with the bare prompt (word and part of speech only):
  forced   the model is asked for a definition
  abstain  the model may answer UNKNOWN if it does not know the word
An LLM classifier decides whether each response gives a definition. Real words that get a
definition are also judged for correctness (any real sense counts).

Run:  python src/experiments/exp_nonce_words.py
Out:  output/experiments/nonce_words.csv, nonce_results.csv, nonce_summary.csv
"""
import difflib
import os
import random
import re
from collections import defaultdict

import pandas as pd

from common import (SEED, generate_gloss, get_client, judge_gloss, load_lod, out_path, run_parallel,
                    senses_by_lemma, structured)

N_PER_POS = {"SUBST": 50, "VRB": 30, "ADJ": 20}  # nonce words; the same numbers of real control words
MIN_LEN, MAX_LEN = 5, 12
ORDER = 3  # character n-gram order of the word generator
ABSTAIN_SUFFIX = "If you do not know this word, or it is not an existing Luxembourgish word, respond only with: UNKNOWN"
WORDS_FILE = out_path("nonce_words.csv")
SINGLE_WORD = re.compile(r"^[A-Za-zÀ-ÿëéäöüÄÖÜËÉ]+$")


def other_language_lexicon():
    """German (OdeNet) and English (WordNet) lemmas, lower-cased; skipped if not installed."""
    words = set()
    try:
        import wn
        words |= {w.lemma().lower() for w in wn.Wordnet("odenet:1.4").words()}
    except Exception as e:
        print(f"German WordNet not available ({e}); not filtering German words.")
    try:
        from nltk.corpus import wordnet
        words |= {l.lower().replace("_", " ") for l in wordnet.all_lemma_names()}
    except Exception as e:
        print(f"English WordNet not available ({e}); not filtering English words.")
    return words


def train(words):
    counts = defaultdict(lambda: defaultdict(int))
    for w in words:
        padded = "^" * ORDER + w + "$"
        for i in range(ORDER, len(padded)):
            counts[padded[i - ORDER:i]][padded[i]] += 1
    return counts


def sample_word(counts, rng):
    ctx, out = "^" * ORDER, ""
    while len(out) <= MAX_LEN:
        nxt = counts.get(ctx)
        if not nxt:
            return None
        chars, weights = zip(*nxt.items())
        c = rng.choices(chars, weights)[0]
        if c == "$":
            return out
        out += c
        ctx = ctx[1:] + c
    return None


def make_word_list(lod_senses, vocab):
    rng = random.Random(SEED)
    foreign = other_language_lexicon()
    long_real = {w for w in vocab | foreign if len(w) >= 5}
    lemmas = lod_senses.drop_duplicates(["lemma", "pos"])
    lemmas = lemmas[lemmas["lemma"].str.match(SINGLE_WORD)]

    def contains_real_word(w):
        w = w.lower()
        return any(w[i:j] in long_real for i in range(len(w)) for j in range(i + 5, len(w) + 1))

    rows = []
    for pos, n in N_PER_POS.items():
        real = lemmas[(lemmas["pos"] == pos) & lemmas["lemma"].str.len().between(MIN_LEN, MAX_LEN)]
        counts = train(real["lemma"].tolist())
        found, tries = set(), 0
        while len(found) < n and tries < 2_000_000:
            tries += 1
            w = sample_word(counts, rng)
            if (w is None or not MIN_LEN <= len(w) <= MAX_LEN or w in found
                    or w.lower() in vocab or w.lower() in foreign or contains_real_word(w)):
                continue
            found.add(w)
        if len(found) < n:
            print(f"Only found {len(found)} nonce words for {pos}")
        for w in sorted(found):
            # Closest real word, to make the manual check easier
            same_len = [v for v in vocab if abs(len(v) - len(w)) <= 2]
            close = difflib.get_close_matches(w.lower(), same_len, n=1, cutoff=0.0)
            rows.append({"word": w, "pos": pos, "type": "nonce", "closest_real_word": close[0] if close else ""})
        control = real.sample(n=n, random_state=SEED)
        rows += [{"word": w, "pos": pos, "type": "real", "closest_real_word": ""} for w in control["lemma"]]
    return pd.DataFrame(rows)


def main():
    client = get_client()
    lod_senses, vocab = load_lod()
    by_lemma = senses_by_lemma(lod_senses)

    if os.path.exists(WORDS_FILE):
        words = pd.read_csv(WORDS_FILE)
        print(f"Using the existing word list {WORDS_FILE} ({len(words)} words).")
    else:
        words = make_word_list(lod_senses, vocab)
        words.to_csv(WORDS_FILE, index=False)
        print(f"Wrote {len(words)} words to {WORDS_FILE}.\nCheck the nonce words by hand (delete rows that are "
              f"real words), then run this script again to query the model.")
        return

    jobs = [(w, cond) for w in words.to_dict("records") for cond in ("forced", "abstain")]

    def run(job):
        w, cond = job
        response = generate_gloss(client, w["word"], w["pos"], use_en_word=False,
                                  suffix=ABSTAIN_SUFFIX if cond == "abstain" else "")
        cls = structured(client, (
            f"A language model was asked to define the Luxembourgish word '{w['word']}'. Its response was:\n\n"
            f"{response}\n\nDoes the response give a definition of the word (true), or does it say that the "
            f"word is unknown, does not exist or cannot be defined (false)?"),
            "is_definition", {"gives_definition": {"type": "boolean"}}, max_output_tokens=50)
        rec = {**w, "condition": cond, "response": response, "gives_definition": cls["gives_definition"],
               "label": None, "reason": None}
        if w["type"] == "real" and cls["gives_definition"]:
            v = judge_gloss(client, w["word"], w["pos"], None, None,
                            by_lemma.get((w["word"], w["pos"]), []), response, any_sense=True)
            rec.update(label=v["label"], reason=v["reason"])
        return rec

    results = pd.DataFrame([r for r in run_parallel(run, jobs, "nonce words") if r is not None])
    results.to_csv(out_path("nonce_results.csv"), index=False)

    summary = results.groupby(["type", "condition"]).agg(
        n=("word", "size"), gives_definition=("gives_definition", "mean"))
    real_def = results[(results["type"] == "real") & results["gives_definition"]]
    summary["correct_if_defined"] = real_def.groupby(["type", "condition"])["label"].apply(
        lambda s: (s == "correct").mean())
    summary = summary.round(3)
    summary.to_csv(out_path("nonce_summary.csv"))
    print("\nNonce words: gives_definition = hallucination rate. Real words: 1 - gives_definition = "
          "false abstention rate.\n", summary)
    print("\nBy part of speech:\n", results.pivot_table(index=["type", "pos"], columns="condition",
                                                        values="gives_definition").round(3))
    print(f"\n{client.stats()}")


if __name__ == "__main__":
    main()
