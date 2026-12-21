import os
from openai import OpenAI
import pandas as pd
from google import genai
from google.genai import types
try:
    from src.utils.openai_cache import CachedOpenAI
    from src.utils.lod_pos import pos_name
    from src.utils.zero_shot_prompt import context_prompt, translation, openai_request
except ImportError:
    from utils.openai_cache import CachedOpenAI
    from utils.lod_pos import pos_name
    from utils.zero_shot_prompt import context_prompt, translation, openai_request

OPENAI_MODEL = "gpt-5.6-terra"
N_SAMPLES = 1000
SEED = 42

def generate_luxembourgish_gloss(client, row):

    # Same LOD information as Step 3 (translations, clarifiers, example sentence), without the
    # list of the word's other senses; see src/utils/zero_shot_prompt.py
    prompt = {"text": context_prompt(
        row["lemma"], pos_name(row["pos"]),
        translation(row["en_word"], row["en_definition"]),
        translation(row["de_word"], row["de_definition"]),
        translation(row["fr_word"], row["fr_definition"]),
        row["sentence"],
    )}

    if type(client) == genai.client.Client:
        response = client.models.generate_content(
            model="gemini-3-pro-preview",
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                #max_output_tokens=100,
                top_p=0.95,
                top_k=20,
                thinking_config=types.ThinkingConfig(thinking_level="low")
            )
        )
        gloss = response.text.strip()

    elif isinstance(client, CachedOpenAI):
        gloss = client.create(**openai_request(OPENAI_MODEL, prompt["text"])).strip()
    
    return gloss


if __name__ == "__main__":
    #client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY_Trux"))
    client = CachedOpenAI(OpenAI(api_key=os.environ.get("OPENAI_API_KEY")))
    output_file = "output/zero_shot_generated_glosses.csv"
    # Senses with a translated WordNet gloss (Step 3), so that each zero-shot gloss can be compared with one
    df = pd.read_csv("output/multilingual_definitions_translated.csv", sep="\t")

    # Fixed shuffle, then the first N_SAMPLES rows: raising N_SAMPLES keeps the earlier
    # sample and adds new words to it. Already generated glosses come from the cache.
    df = df.sample(frac=1, random_state=SEED).head(N_SAMPLES)
    for idx, row in df.iterrows():
        word = row["lemma"]
        try:
            gloss = generate_luxembourgish_gloss(client, row)
            df.at[idx, "gloss"] = gloss
            print(f"Word: {word}")
            print(f"Gloss in Luxembourgish: {gloss}")
        except Exception as e:
            print(f"An error occurred while processing the word {word}: {e}")

    os.makedirs("output", exist_ok=True)
    df.dropna(subset=["gloss"]).to_csv(output_file, index=False)
    if isinstance(client, CachedOpenAI):
        print(f"Generated {df['gloss'].notna().sum()} / {len(df)} glosses ({client.stats()})")
