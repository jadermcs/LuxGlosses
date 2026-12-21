"""Shared code for the experiment on made-up words and for Steps 3 and 6 (model, API calls, LOD).

Uses the same model and API cache as the main pipeline; the bare zero-shot prompt is in
src/utils/zero_shot_prompt.py.
"""
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import sys
import xml.etree.ElementTree as ET

import pandas as pd
from openai import BadRequestError, OpenAI

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from utils.lod_pos import pos_name  # noqa: E402
from utils.openai_cache import CachedOpenAI  # noqa: E402
from utils.zero_shot_prompt import disambiguation, openai_request, zero_shot_prompt  # noqa: E402

MODEL = "gpt-5.6-terra"
SEED = 42
LOD_XML_FILE = "data/new_lod-art.xml"
OUT_DIR = "output/experiments"


def get_client():
    return CachedOpenAI(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")))


def out_path(name):
    os.makedirs(OUT_DIR, exist_ok=True)
    return os.path.join(OUT_DIR, name)


def missing(x):
    return x is None or (isinstance(x, float) and pd.isna(x)) or x == ""


# ---------------------------------------------------------------- data

def load_lod():
    """Parse the LOD XML once.

    Returns
      senses: DataFrame with one row per (entry, meaning): lemma, pos, code, en_word, en_definition
      vocabulary: set of lower-cased Luxembourgish word forms (lemmas, inflected forms and
                  every word of the example sentences)
    """
    root = ET.parse(LOD_XML_FILE).getroot()
    rows, vocab = [], set()
    for entry in root:
        lemma_el = entry.find("./lemma")
        if lemma_el is None or not lemma_el.text:
            continue
        lemma = lemma_el.text.strip()
        vocab.add(lemma.lower())
        pos_el = entry.find("./microStructure/partOfSpeech")
        pos = pos_el.text if pos_el is not None else None
        for el in entry.iter():
            if el.tag in ("form", "inflectedHeadword", "pastParticiple", "word") and el.text:
                for tok in el.text.split():
                    vocab.add(tok.strip(".,;:!?\"'()«»„“”").lower())
        for meaning in entry.findall("./microStructure/grammaticalUnit/meaning"):
            en = meaning.find("./targetLanguage[@lang='en']/translation")
            clar = meaning.find("./targetLanguage[@lang='en']/semanticClarifier")
            rows.append({
                "lemma": lemma, "pos": pos, "code": meaning.attrib.get("id"),
                "en_word": en.text if en is not None else None,
                "en_definition": clar.text if clar is not None else None,
            })
    vocab.discard("")
    return pd.DataFrame(rows), vocab


def sense_label(en_word, en_definition):
    if missing(en_word):
        return "(no English translation)"
    return en_word if missing(en_definition) else f"{en_word} [{en_definition}]"


def sense_list(senses):
    """Numbered list of LOD senses (rows with en_word/en_definition) for prompts."""
    return "\n".join(f"{i}. {sense_label(s['en_word'], s['en_definition'])}"
                     for i, s in enumerate(senses, start=1))


# ---------------------------------------------------------------- generation

def generate_gloss(client, word, pos=None, en_word=None, en_definition=None,
                   use_en_word=True, use_hint=True, temperature=0.1, suffix="", cache_tag=None):
    """Zero-shot gloss with the bare prompt (zero_shot_prompt), i.e. without the LOD context of Step 4."""
    dis = disambiguation(en_word if use_en_word else None, en_definition if (use_en_word and use_hint) else None)
    prompt = zero_shot_prompt(word, pos_name(pos) if pos else None, dis, suffix=suffix)
    return client.create(cache_tag=cache_tag, **openai_request(MODEL, prompt, temperature=temperature)).strip()


NO_QUOTES = "\n\nDo not use quotation marks in your answer."
RETRIES = 3
# The broken outputs sometimes still parse: the string is closed by chance later on, after garbage
DEGENERATE_MARKERS = ("”}", "numerusform", "to=system", "to=assistant")


def degenerate(value):
    if isinstance(value, str):
        return any(m in value for m in DEGENERATE_MARKERS) or len(value) > 1500
    if isinstance(value, dict):
        return any(degenerate(v) for v in value.values())
    if isinstance(value, list):
        return any(degenerate(v) for v in value)
    return False


def structured(client, prompt, name, properties, max_output_tokens=400, cache_tag=None):
    """Call the model with a strict JSON schema and return the parsed object.

    Two failures of the model are retried: the JSON breaks off when the model closes a string with a
    typographic quote (then degenerates until max_output_tokens), and the API sometimes rejects a
    harmless prompt as 'invalid_prompt'. Retries add an instruction not to use quotation marks, which
    fixes both in our tests; the first attempt is the plain prompt, so earlier cached answers are reused.
    """
    schema = {"type": "object", "properties": properties,
              "required": list(properties), "additionalProperties": False}
    last_error = None
    for attempt in range(RETRIES + 1):
        p = prompt if attempt == 0 else prompt + NO_QUOTES
        tag = cache_tag if attempt <= 1 else f"{cache_tag or ''}|retry-{attempt}"
        try:
            text = client.create(
                cache_tag=tag,
                model=MODEL, input=p,
                text={"format": {"type": "json_schema", "name": name, "strict": True, "schema": schema}},
                max_output_tokens=max_output_tokens, temperature=0.1, reasoning={"effort": "none"},
            )
            parsed = json.loads(text)
            if degenerate(parsed):
                raise json.JSONDecodeError("degenerate output inside a string value", text, 0)
            return parsed
        except json.JSONDecodeError as e:
            last_error = e
        except BadRequestError as e:
            if getattr(e, "code", None) != "invalid_prompt":
                raise
            last_error = e
    raise last_error


# ---------------------------------------------------------------- single-gloss judge

JUDGE_PROMPT = (
    "You are an expert lexicographer of Luxembourgish. Below is a gloss (dictionary definition), written in "
    "Luxembourgish, for a Luxembourgish word.\n\n"
    "Luxembourgish word: {lemma}\n"
    "Part of speech: {pos}\n"
    "Intended sense: {intended}\n"
    "All senses of this word in the Luxembourgish Online Dictionary (LOD), by English translation:\n{all_senses}\n\n"
    "Gloss: {gloss}\n\n"
    "Tasks (write your answers in English):\n"
    "1. label: \"correct\" if the gloss accurately defines the intended sense (even if its wording could be "
    "improved); \"other_sense\" if it accurately defines a different real sense of this word but not the intended "
    "one; \"incorrect\" if it does not accurately define any real sense of the word.\n"
    "2. reason: Explain your label in one sentence."
)


def judge_gloss(client, lemma, pos, en_word, en_definition, all_senses, gloss, any_sense=False):
    """Judge one gloss against the intended sense. all_senses: list of dicts with en_word/en_definition.
    any_sense=True: there is no single intended sense, any real sense of the word counts as correct."""
    intended = ("any real sense of the word (the gloss counts as correct if it accurately defines one of them)"
                if any_sense else f"{sense_label(en_word, en_definition)} (English translation)")
    prompt = JUDGE_PROMPT.format(
        lemma=lemma, pos=pos_name(pos), intended=intended,
        all_senses=sense_list(all_senses) or "(none listed)", gloss=gloss)
    return structured(client, prompt, "gloss_label", {
        "label": {"type": "string", "enum": ["correct", "other_sense", "incorrect"]},
        "reason": {"type": "string"},
    })


def run_parallel(fn, items, desc, workers=8):
    """fn(item) for all items with a thread pool; a failed item gives None (retried on the next run)."""
    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fn, item): i for i, item in enumerate(items)}
        for n_done, fut in enumerate(as_completed(futures), start=1):
            i = futures[fut]
            try:
                results[i] = fut.result()
            except Exception as e:
                print(f"[{desc}] item {i} failed: {e}")
            if n_done % 50 == 0 or n_done == len(items):
                print(f"[{desc}] {n_done}/{len(items)}")
    return results


def senses_by_lemma(senses):
    """{(lemma, pos): [sense dicts]} from the LOD senses DataFrame."""
    out = {}
    for rec in senses.to_dict("records"):
        out.setdefault((rec["lemma"], rec["pos"]), []).append(rec)
    return out
