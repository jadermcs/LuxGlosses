"""The zero-shot gloss prompt, shared by Step 4 and the experiments in src/experiments/."""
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
