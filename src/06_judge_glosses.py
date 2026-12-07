"""Step 6 (optional): LLM judge comparing the zero-shot gloss and the translated WordNet gloss.

For each sense, the judge sees both glosses (blind, in random order) together with what LOD
says about the Luxembourgish sense: the English, German and French translations, the LOD
example sentence and the other senses of the word. The example sentence and the German and
French translations matter: judged against the English translation alone, a gloss that
defines the English word (instead of the Luxembourgish word) would look correct.

For each gloss, the judge checks a fixed list of error categories (ERROR_CATEGORIES), the
typical errors of zero-shot glosses, and says for each whether the gloss makes this error,
with a one-sentence explanation if it does. Grammar, spelling and style of the Luxembourgish
are deliberately not evaluated. It also gives an overall label per gloss, a one-sentence
description of the difference, and its preference.

Run:  python src/06_judge_glosses.py
Out:  output/gloss_comparison_results.csv, one row per sense with, for each error category,
      ZS_<category> / trans_<category> (True/False) and ZS_<category>_why / trans_<category>_why
"""
import os
import random
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "experiments"))
from common import get_client, load_lod, missing, run_parallel, sense_list, senses_by_lemma, structured  # noqa: E402
from utils.lod_pos import pos_name  # noqa: E402

MODEL = 'gpt-5.6-terra'  # used via experiments/common.py
N_SAMPLES = 1000
SEED = 42
OUTPUT_FILE = 'output/gloss_comparison_results.csv'

# Typical errors of zero-shot glosses (from a manual comparison with the translated glosses).
ERROR_CATEGORIES = {
    "wrong_sense": "The gloss defines a different sense of the Luxembourgish word than the intended one "
                   "(another of its senses).",
    "translation_sense": "The gloss defines a meaning of one of the translations (e.g. the English word) that "
                         "the Luxembourgish word does not have in this sense; e.g. for Kierzung 'cut' "
                         "(Kürzung, a reduction), a definition of cutting something with a knife.",
    "unrelated_meaning": "The gloss describes a meaning the Luxembourgish word does not have at all, and that is "
                         "not explained by one of the translations.",
    "wrong_pos": "The gloss does not fit the part of speech (e.g. a verb defined like a noun).",
    "too_broad": "The gloss is so general that it does not identify the concept; it would fit many other, "
                 "clearly different words equally well. Do not flag glosses that are only somewhat general.",
    "too_narrow": "The gloss restricts the meaning so much (e.g. to one gender, context, purpose or kind of "
                  "thing) that common uses of the word in this sense, such as the example sentence, are clearly "
                  "excluded. Do not flag glosses that merely mention typical cases or could be slightly more general.",
    "usage_specific": "Instead of the general meaning of the sense, the gloss describes particular usages within it: "
                      "it lists typical objects, situations or contexts, adds a typical purpose, setting or frequency "
                      "(e.g. 'often', 'especially'), or describes one typical case, so that these details look like "
                      "part of the meaning. Flag this even if other uses are not strictly excluded; do not flag "
                      "details that every use of the word in this sense has.",
    "extraneous_content": "The gloss adds content that does not belong in a definition: encyclopedic information, "
                          "typical uses, causes, or details that are not part of the meaning.",
    "factual_error": "The gloss states something that is factually false.",
    "circular": "The gloss uses the word itself or a word of the same word family.",
    "unclear_meaning": "Part of the gloss does not make sense or a word in it is used with a meaning that "
                       "distorts the definition, so the definition is unclear. Do not count grammar, spelling "
                       "or style errors that leave the meaning clear.",
}

PROMPT = (
    "You are an expert lexicographer of Luxembourgish. Below are two glosses (dictionary definitions), written "
    "in Luxembourgish, for the same sense of a Luxembourgish word, and what the Luxembourgish Online Dictionary "
    "(LOD) says about this sense.\n\n"
    "Luxembourgish word: {lemma}\n"
    "Part of speech: {pos}\n"
    "Intended sense, as translated in LOD:\n"
    "  English: {en}\n  German: {de}\n  French: {fr}\n"
    "LOD example sentence for the intended sense: {sentence}\n"
    "All senses of this word in LOD, by English translation:\n{all_senses}\n\n"
    "The intended sense is the meaning of the Luxembourgish word in the example sentence. The translations "
    "point to it, but they are approximate: a translation word can have meanings that the Luxembourgish word "
    "does not have. The example sentence shows only one use of the sense and does not mark its limits: do not "
    "expect a gloss to describe the particular situation of the example, and judge the sense from the example "
    "and the translations together.\n\n"
    "Gloss A: {gloss_a}\n"
    "Gloss B: {gloss_b}\n\n"
    "Tasks (write your answers in English, and always refer to the glosses as \"Gloss A\" and \"Gloss B\"):\n"
    "1. For each gloss separately, check each of these error categories. Set error to true only if the gloss "
    "clearly makes this error; then explain it in one sentence in explanation. Otherwise set error to false "
    "and leave explanation empty. Do not evaluate grammar, spelling or style of the Luxembourgish.\n"
    "{categories}\n"
    "2. label: For each gloss, \"correct\" if a reader would understand the intended sense of the Luxembourgish "
    "word from it, even if its wording could be improved or it has a minor problem (e.g. it is a little too narrow "
    "or too broad, or adds some extra content); \"incorrect\" if it defines a different meaning, does not identify "
    "the intended sense, or misrepresents it.\n"
    "3. difference: Describe in one sentence how the two glosses differ.\n"
    "4. preference: Say which gloss you prefer: \"A\" or \"B\"; \"both\" if both are equally good; or "
    "\"neither\" if neither of them is acceptable. preference_reason: Explain your choice in one sentence."
)

CATEGORY_LIST = "\n".join(f"   - {name}: {desc}" for name, desc in ERROR_CATEGORIES.items())

ERROR_ITEM = {"type": "object", "properties": {"error": {"type": "boolean"}, "explanation": {"type": "string"}},
              "required": ["error", "explanation"], "additionalProperties": False}
GLOSS_ASSESSMENT = {
    "type": "object",
    "properties": {**{name: ERROR_ITEM for name in ERROR_CATEGORIES},
                   "label": {"type": "string", "enum": ["correct", "incorrect"]}},
    "required": list(ERROR_CATEGORIES) + ["label"], "additionalProperties": False,
}
SCHEMA = {
    "gloss_a": GLOSS_ASSESSMENT,
    "gloss_b": GLOSS_ASSESSMENT,
    "difference": {"type": "string"},
    "preference": {"type": "string", "enum": ["A", "B", "both", "neither"]},
    "preference_reason": {"type": "string"},
}


def translation(word, definition):
    if missing(word):
        return "(none)"
    return word if missing(definition) else f"{word} [{definition}]"


def name_glosses(text, zs_is_a):
    """Replace 'Gloss A'/'Gloss B' in the judge's explanations by 'the zero-shot/translated gloss'."""
    names = {'A': 'zero-shot' if zs_is_a else 'translated', 'B': 'translated' if zs_is_a else 'zero-shot'}
    text = re.sub(r'\b[Gg]loss ([AB])\b', lambda m: f"the {names[m.group(1)]} gloss", text)
    # Fallbacks for a bare 'A'/'B': mid-sentence (", while B is too broad"), where a capital
    # A/B cannot be an English article, and at a sentence start only if a verb follows
    # ("A is more precise"), so that the article in "A person who ..." is left alone.
    bare = lambda m: f"{m.group(1)}the {names[m.group(2)]} gloss"
    text = re.sub(r'([a-z,;:)]\s+)([AB])(?![\w\'’-])', bare, text)
    verbs = (r'is|was|has|does|can|could|would|may|might|seems|sounds|reads|remains|matches|captures|defines|'
             r'describes|gives|includes|uses|focuses|adds|provides|fits|reflects|covers|conveys|treats|frames|'
             r'misses|omits|lacks|refers|restricts|limits|narrows|broadens|emphasizes|mentions|states|suggests|'
             r'implies|identifies|specifies|introduces|contains|better|more|less|only|also|correctly|incorrectly|'
             r'accurately|directly|clearly|explicitly|precisely|appropriately|specifically|properly|too|overly')
    text = re.sub(rf'(^|[.;:!?]\s+)([AB])(?=\s+(?:{verbs})\b)', bare, text)
    # Capitalise sentence starts
    return re.sub(r'(^|[.!?]\s+)the ', lambda m: f"{m.group(1)}The ", text)


def load_pairs():
    zs = pd.read_csv('output/zero_shot_generated_glosses.csv')
    trans = pd.read_csv('output/multilingual_definitions_translated.csv', sep='\t')
    trans = trans.rename(columns={'lux_definition': 'gloss', 'confidence': 'wn_similarity',
                                  'definition_language': 'wn_language', 'wn_definition': 'wn_definition'})
    keys = ['lemma', 'pos', 'code', 'en_word', 'en_definition']
    context = ['de_word', 'de_definition', 'fr_word', 'fr_definition', 'sentence']
    wordnet = ['wn_definition', 'wn_language', 'wn_similarity']
    data = pd.merge(zs[keys + context + ['gloss']], trans[keys + wordnet + ['gloss']], on=keys, how='inner',
                    suffixes=('_ZS', '_trans'))
    # Fixed shuffle, then the first N_SAMPLES pairs
    return data.sample(frac=1, random_state=SEED).head(N_SAMPLES)


def main():
    client = get_client()
    data = load_pairs()
    by_lemma = senses_by_lemma(load_lod()[0])

    def judge(row):
        # Blind: random but deterministic order per sense, so the request (and its cache entry) is stable
        zs_is_a = random.Random(f"{SEED}-{row['code']}").random() < 0.5
        gloss_a, gloss_b = (row['gloss_ZS'], row['gloss_trans']) if zs_is_a else (row['gloss_trans'], row['gloss_ZS'])
        prompt = PROMPT.format(
            lemma=row['lemma'], pos=pos_name(row['pos']),
            en=translation(row['en_word'], row['en_definition']),
            de=translation(row['de_word'], row['de_definition']),
            fr=translation(row['fr_word'], row['fr_definition']),
            sentence=row['sentence'].strip() if not missing(row['sentence']) else "(none)",
            all_senses=sense_list(by_lemma.get((row['lemma'], row['pos']), [])) or "(none listed)",
            gloss_a=gloss_a, gloss_b=gloss_b, categories=CATEGORY_LIST)
        j = structured(client, prompt, "gloss_error_judgement", SCHEMA, max_output_tokens=2500)

        zs, tr = (j['gloss_a'], j['gloss_b']) if zs_is_a else (j['gloss_b'], j['gloss_a'])
        out = {k: row[k] for k in ['lemma', 'pos', 'code', 'en_word', 'en_definition', 'de_word', 'fr_word',
                                   'sentence', 'gloss_ZS', 'gloss_trans', 'wn_definition', 'wn_language',
                                   'wn_similarity']}
        out.update({'label_ZS': zs['label'], 'label_trans': tr['label']})
        for name in ERROR_CATEGORIES:
            for prefix, a in [('ZS', zs), ('trans', tr)]:
                out[f'{prefix}_{name}'] = a[name]['error']
                out[f'{prefix}_{name}_why'] = name_glosses(a[name]['explanation'], zs_is_a) if a[name]['error'] else ''
        out['difference'] = name_glosses(j['difference'], zs_is_a)
        out['preferred'] = {'both': 'both', 'neither': 'neither',
                            'A': 'zero-shot' if zs_is_a else 'translated',
                            'B': 'translated' if zs_is_a else 'zero-shot'}[j['preference']]
        out['preference_reason'] = name_glosses(j['preference_reason'], zs_is_a)
        out['zs_shown_first'] = zs_is_a
        return out

    results = [r for r in run_parallel(judge, data.to_dict('records'), 'judge') if r is not None]
    df = pd.DataFrame(results)
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"Judged {len(df)} of {len(data)} pairs; failed ones are retried on the next run. ({client.stats()})")
    if not len(df):
        return
    print("\nCorrect:", {p: round((df[f'label_{p}'] == 'correct').mean(), 3) for p in ['ZS', 'trans']})
    rates = pd.DataFrame({p: [df[f'{p}_{c}'].mean() for c in ERROR_CATEGORIES] for p in ['ZS', 'trans']},
                         index=list(ERROR_CATEGORIES)).round(3)
    print("\nShare of glosses with each error:\n", rates.to_string())
    print("\nPreferred:", df['preferred'].value_counts().to_dict())


if __name__ == "__main__":
    main()
