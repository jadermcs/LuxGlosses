"""Direct (zero-shot) gloss prompts.

context_prompt: Step 4. The model sees the sense as the LOD describes it (English, German and French
translations with their clarifiers, and the example sentence), i.e. the same LOD information as the
WordNet-based method in Step 3 except the list of the word's other senses.
zero_shot_prompt: the bare prompt (word, part of speech, optionally the English translation), used by
the experiment on made-up words in src/experiments/, for which there is no LOD context.
"""
import pandas as pd

SYSTEM_PROMPT = "You are a helpful assistant that writes glosses in Luxembourgish."


def disambiguation(en_word=None, en_definition=None):
    """English translation of the sense, with the LOD sense hint if there is one."""
    if not pd.isna(en_word) and en_word is not None:
        if not pd.isna(en_definition) and en_definition is not None:
            return f"'{en_word} [{en_definition}]'"
        return f"'{en_word}'"
    return ""


def zero_shot_prompt(word, pos, disambiguation="", suffix=""):
    """pos: readable part of speech (see utils.lod_pos.pos_name), or None to leave it out."""
    word_desc = f"Luxembourgish {pos} '{word}'" if pos else f"Luxembourgish word '{word}'"
    sense = f" (EN: {disambiguation})" if disambiguation else ""
    fits_pos = "The definition must fit the word's part of speech. " if pos else ""
    return (
        f"Given the {word_desc}{sense}, generate a definition for this word in Luxembourgish. "
        f"{fits_pos}"
        "Do not use the word itself, or words formed from it, in the definition. "
        "Respond only with the definition in Luxembourgish."
        + (f" {suffix}" if suffix else "")
    )


def _missing(x):
    return x is None or (isinstance(x, float) and pd.isna(x)) or str(x).strip() == ""


def translation(word, clarifier):
    """'word [clarifier]', as in the Step 3 prompt; '(none)' if there is no translation."""
    if _missing(word):
        return "(none)"
    return f"{word} [{clarifier}]" if not _missing(clarifier) else f"{word}"


def context_prompt(word, pos, en, de, fr, sentence):
    """Step 4 prompt. en/de/fr: translations as returned by translation(); sentence: LOD example or None."""
    sentence = "(none)" if _missing(sentence) else str(sentence).strip()
    return (
        f"Given the Luxembourgish {pos} '{word}', generate a definition for this word in Luxembourgish "
        "for the intended sense described below. "
        "The definition must fit the word's part of speech. "
        "Do not use the word itself, or words formed from it, in the definition.\n\n"
        "Intended sense, as translated in the Luxembourgish Online Dictionary (LOD):\n"
        f"  English: {en}\n"
        f"  German: {de}\n"
        f"  French: {fr}\n"
        f"LOD example sentence for the intended sense: {sentence}\n\n"
        "The intended sense is the meaning of the Luxembourgish word in the example sentence. The "
        "translations point to it, but they are approximate: a translation word can have meanings that "
        "the Luxembourgish word does not have.\n\n"
        "Respond only with the definition in Luxembourgish."
    )


def openai_request(model, prompt, temperature=0.1, max_output_tokens=100):
    return dict(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        reasoning={"effort": "none"},
    )
