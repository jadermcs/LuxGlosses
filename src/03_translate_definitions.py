"""Step 3: choose the WordNet definition of each sense and translate it to Luxembourgish.

For each sense, one call to MODEL sees what LOD says about the sense (translations with
clarifiers, example sentence, the word's other senses) and the top candidates of Step 2. It
first labels each candidate as match / partial (clearly broader or narrower) / no, then chooses
a candidate labelled match, or "none", and translates the chosen definition. Labelling and choosing come first in the answer, so
the translation cannot influence them; a choice not labelled match counts as none. If several
senses of the same word (lemma + POS) get the same synset, only the one with the highest Step 2
score keeps it; the others count as none.

Run:  python src/03_translate_definitions.py [--max-tokens N]
      --max-tokens stops sending new requests once N tokens (input + output) were used in this run;
      answers already received are cached, so the next run continues with the remaining senses.

Out: output/multilingual_definitions_translated.csv  senses with a chosen definition: wn_choice,
         wn_synset, wn_definition, definition_language, confidence (Step 2 score), lux_definition
     output/multilingual_definitions_no_match.csv    senses where no candidate fits
"""
import argparse
import os
import sys
import threading

import pandas as pd
from openai import OpenAI

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments"))
from common import run_parallel, structured  # noqa: E402  (MODEL is set in experiments/common.py)
from utils.lod_pos import pos_name  # noqa: E402
from utils.openai_cache import CachedOpenAI  # noqa: E402

TOP_K = 3  # as in Step 2
OUTPUT_FILE = "output/multilingual_definitions_translated.csv"
NO_MATCH_FILE = "output/multilingual_definitions_no_match.csv"
LANG_NAMES = {"en": "English", "de": "German"}
CANDIDATE_COLUMNS = ["wn_synset", "wn_lemmas", "wn_definition", "definition_language", "confidence", "wn_found_via"]

PROMPT = (
    "You are an expert lexicographer of Luxembourgish. Below is one sense of a Luxembourgish word from the "
    "Luxembourgish Online Dictionary (LOD), and candidate definitions for it taken from WordNets "
    "(synonyms: definition).\n\n"
    "Luxembourgish word: {lemma}\n"
    "Part of speech: {pos}\n"
    "Intended sense, as translated in LOD:\n"
    "  English: {en}\n  German: {de}\n  French: {fr}\n"
    "LOD example sentence for the intended sense: {sentence}\n"
    "All senses of this word in LOD, by English translation:\n{all_senses}\n\n"
    "The intended sense is the meaning of the Luxembourgish word in the example sentence. The translations "
    "point to it, but they are approximate: a translation word can have meanings that the Luxembourgish word "
    "does not have, and the candidates were found by looking up the translation words.\n\n"
    "Candidates:\n{candidates}\n\n"
    "Tasks:\n"
    "1. fits: For each candidate, give one label:\n"
    "   - \"match\": it accurately defines the intended sense of the Luxembourgish word and could serve as its "
    "dictionary definition (small differences in wording or scope are fine).\n"
    "   - \"partial\": it captures the intended sense only approximately: it is clearly broader or narrower (e.g. "
    "it adds a restriction to a particular kind, context or purpose that the sense does not have, or leaves out "
    "one that it has), or covers only part of it.\n"
    "   - \"no\": it defines a different meaning (another sense of the Luxembourgish word, a meaning of a "
    "translation word that the Luxembourgish word does not have in this sense, or something unrelated).\n"
    "2. choice: The number of the candidate labelled \"match\" that defines the intended sense best, or "
    "\"none\" if no candidate is labelled \"match\". Do not choose a candidate only because it is the closest "
    "one: \"none\" is a normal answer.\n"
    "3. translation: If you chose a candidate, translate its definition to Luxembourgish. Do not use the "
    "Luxembourgish word itself in the definition. Stay as close as possible to the original definition, but "
    "modify it if the Luxembourgish translation would otherwise sound unnatural. If your choice is \"none\", "
    "leave translation empty."
)


class BudgetExhausted(Exception):
    pass


class TokenBudget:
    """Wraps the OpenAI client: counts the tokens of real (uncached) calls and refuses new calls
    once max_tokens is reached."""

    def __init__(self, client, max_tokens=None):
        self._client, self.max_tokens = client, max_tokens
        self.used, self.lock = 0, threading.Lock()
        self.responses = self

    def create(self, **request):
        with self.lock:
            if self.max_tokens is not None and self.used >= self.max_tokens:
                raise BudgetExhausted()
        response = self._client.responses.create(**request)
        with self.lock:
            self.used += response.usage.total_tokens
        return response


def translation(word, clarifier):
    if not word:
        return "(none)"
    return f"{word} [{clarifier}]" if clarifier else word


def senses_by_lemma(path="data/lod_multilingual_words.csv"):
    lod = pd.read_csv(path, sep="\t", keep_default_na=False).groupby("meaning", sort=False).first()
    lod = lod[~lod.index.str.endswith("_EGS")]
    out = {}
    for s in lod.to_dict("records"):
        out.setdefault((s["lemma"], s["pos"]), []).append(s)
    return out


def candidates(row):
    """[(k, column suffix values)] of the sense's candidates."""
    return [(k, {c: row[f"{c}_{k}"] for c in CANDIDATE_COLUMNS})
            for k in range(1, TOP_K + 1) if row.get(f"wn_synset_{k}")]


def choose_and_translate(client, row, all_senses):
    cands = candidates(row)
    lines = []
    for k, c in cands:
        lemmas = f"{c['wn_lemmas']}: " if c["wn_lemmas"] else ""
        lines.append(f"{k}. ({LANG_NAMES[c['definition_language']]}) {lemmas}{c['wn_definition']}")
    prompt = PROMPT.format(
        lemma=row["lemma"], pos=pos_name(row["pos"]),
        en=translation(row["en_word"], row["en_definition"]),
        de=translation(row["de_word"], row["de_definition"]),
        fr=translation(row["fr_word"], row["fr_definition"]),
        sentence=row["sentence"].strip() or "(none)",
        all_senses="\n".join(f"{i}. {translation(s['en_word'], s['en_definition'])}"
                             for i, s in enumerate(all_senses, 1)) or "(none listed)",
        candidates="\n".join(lines))
    ids = [str(k) for k, _ in cands]
    answer = structured(client, prompt, "definition_choice", {
        "fits": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["candidate", "fit"],
            "properties": {"candidate": {"type": "string", "enum": ids},
                           "fit": {"type": "string", "enum": ["match", "partial", "no"]}}}},
        "choice": {"type": "string", "enum": ids + ["none"]},
        "translation": {"type": "string"},
    }, max_output_tokens=600)
    fits = {f["candidate"]: f["fit"] for f in answer["fits"]}
    if set(fits) != set(ids):
        raise ValueError(f"fit labels for {sorted(fits)}, expected {ids}")
    answer["fits"] = fits
    # A choice that the model itself did not label "match" counts as none
    if answer["choice"] != "none" and fits[answer["choice"]] != "match":
        answer["choice"] = "none"
    if answer["choice"] != "none" and not answer["translation"].strip():
        raise ValueError(f"candidate {answer['choice']} chosen, but no translation")
    return answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-tokens", type=int, help="token budget for new API calls in this run")
    args = ap.parse_args()

    budget = TokenBudget(OpenAI(api_key=os.environ["OPENAI_API_KEY"]), args.max_tokens)
    client = CachedOpenAI(budget)
    data = pd.read_csv("output/multilingual_definitions.csv", sep="\t", keep_default_na=False)
    by_lemma = senses_by_lemma()
    rows = data.to_dict("records")

    def process(row):
        try:
            return choose_and_translate(client, row, by_lemma.get((row["lemma"], row["pos"]), []))
        except BudgetExhausted:
            return "budget"

    # Already answered senses come from the cache; failed ones are retried on the next run
    answers = run_parallel(process, rows, "choose+translate", workers=16)
    skipped = sum(a == "budget" for a in answers)
    answers = [None if a == "budget" else a for a in answers]

    sense_cols = [c for c in data.columns if not any(c.startswith(f"{p}_") for p in CANDIDATE_COLUMNS)]
    chosen, no_match = [], []
    for row, answer in zip(rows, answers):
        if answer is None:
            continue
        fits = ", ".join(f"{k}: {v}" for k, v in sorted(answer["fits"].items()))
        if answer["choice"] == "none":
            no_match.append({**row, "wn_choice": "none", "wn_fits": fits})
            continue
        k = int(answer["choice"])
        out = {c: row[c] for c in sense_cols}
        out.update({"wn_choice": k, "wn_fits": fits, **{c: row[f"{c}_{k}"] for c in CANDIDATE_COLUMNS},
                    "lux_definition": answer["translation"].strip()})
        out["definition_language"] = LANG_NAMES[out["definition_language"]]
        chosen.append(out)

    # Senses are chosen one at a time, so two senses of the same word can get the same synset
    # (LOD often splits a meaning more finely than WordNet). Keep it for the sense with the
    # highest Step 2 score; the others move to the no-match file.
    chosen = pd.DataFrame(chosen)
    duplicates = 0
    if len(chosen):
        chosen["confidence"] = chosen["confidence"].astype(float)
        chosen = chosen.sort_values("confidence", ascending=False, kind="stable")
        dup = chosen.duplicated(["lemma", "pos", "wn_synset"])
        keeper = chosen[~dup].set_index(["lemma", "pos", "wn_synset"])["code"]
        by_code = {r["code"]: r for r in rows}
        for _, r in chosen[dup].iterrows():
            no_match.append({**by_code[r["code"]], "wn_fits": r["wn_fits"],
                             "wn_choice": f"none (candidate {r['wn_choice']} kept for {keeper[(r['lemma'], r['pos'], r['wn_synset'])]})"})
        duplicates = int(dup.sum())
        chosen = chosen[~dup].sort_index()

    os.makedirs("output", exist_ok=True)
    chosen.to_csv(OUTPUT_FILE, sep="\t", index=False)
    pd.DataFrame(no_match).to_csv(NO_MATCH_FILE, sep="\t", index=False)
    failed = sum(a is None for a in answers) - skipped
    print(f"{len(chosen)} senses with a chosen and translated definition, {len(no_match)} without a fitting "
          f"candidate ({duplicates} of them because another sense of the word has the same synset), {failed} failed and {skipped} not reached (token budget); both are done on the next run. "
          f"({client.stats()}, {budget.used} tokens used)")
    if len(chosen):
        print("Chosen candidate:", chosen["wn_choice"].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
