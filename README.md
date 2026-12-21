# LuxGlosses

To set up the environment, run the following commands in the terminal:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 1: Create dataset of Luxembourgish words and their translations
To create a dataset of Luxembourgish words and their respective English, German, and French translations, run the following command:
```bash
python src/01_extract_lod_words.py
```
This will create a file `data/lod_multilingual_words.csv` with the Luxembourgish words and their translations.


### Step 2: Align Luxembourgish words with their respective glosses
To find candidate WordNet definitions for the Luxembourgish senses (from `data/lod_multilingual_words.csv`), run:
```bash
python src/02_align_wordnet_definitions.py
```
For each sense, the synsets of its English (Princeton WordNet 3.0), French (WoNeF) and German (OdeNet) translations are merged into one candidate list via Princeton 3.0 IDs (WoNeF uses them; OdeNet maps to them through its ILI, using `omw-en:1.4`, downloaded on first run). Each candidate (its lemmas and gloss) is compared with one text combining all three translations and their clarifiers, embedded with `google/embeddinggemma-2` (STS prompt); the score is the cosine similarity plus a small bonus for frequent WordNet senses. Senses whose best candidate scores at least 0.85 are kept with their 3 best candidates; Step 3 chooses among them. A definition is the English Princeton gloss, or the German OdeNet gloss for synsets without a Princeton equivalent.

This will create a file `output/multilingual_definitions.csv` with each kept sense and its candidates (`wn_definition_1`–`_3`, `confidence_1`–`_3`, ...).


### Step 3: Choose a definition and translate it to Luxembourgish
Then, to choose and translate the definitions (with `gpt-5.6-terra`, set via `MODEL` in `src/experiments/common.py`; requires the `OPENAI_API_KEY` environment variable), run:
```bash
python src/03_translate_definitions.py
```
In one call per sense, the model sees what LOD says about the sense (translations, example sentence, the word's other senses) and the candidates of Step 2, chooses the candidate that accurately defines the sense, or none (approximate fits are rejected), and translates the chosen definition. If two senses of the same word get the same synset, only the one with the higher Step 2 score keeps it; the other counts as no match.

This will create a file `output/multilingual_definitions_translated.csv` with the chosen definitions (`wn_choice`, `wn_definition`, ...) and their translations in Luxembourgish (`lux_definition`), and `output/multilingual_definitions_no_match.csv` with the senses for which no candidate fits.


### Step 4: Create a dataset of zero-shot LLM-generated glosses for Luxembourgish words
To create a dataset of zero-shot LLM-generated glosses for Luxembourgish words (with `gpt-5.6-terra`, set via `OPENAI_MODEL` in the script; requires `OPENAI_API_KEY`), run:
```bash
python src/04_generate_zero_shot_glosses.py
```
This will create the file `output/zero_shot_generated_glosses.csv` with generated glosses for a random sample of 1,000 word senses that have a translated gloss from Step 3 (`N_SAMPLES`, sampled with a fixed `SEED`). Raising `N_SAMPLES` keeps the existing sample and adds new senses to it. The model is given the word, its part of speech and the same LOD information about the sense that Step 3 uses (English, German and French translations with their clarifiers, and the example sentence), but not the list of the word's other senses and no WordNet candidates (prompt: `context_prompt` in `src/utils/zero_shot_prompt.py`).


### Step 5: Evaluate the translation quality of the translated glosses
To evaluate the translation quality of the translated glosses (using human post-edited translations), `src/05_evaluate_translations.py` can be used. It reports BLEU, chrF++, TER, the acceptance ratio and the length ratio, and saves them to `output/translation_metrics.csv` (overwritten on every run). It reads the post-edited translations from `output/translation_annotations.csv` (columns `code`, `lux_definition`, `necessary_edits`, `done` and `annotator`). Only rows with an entry in `done` are evaluated.


### Step 6 (optional): Compare zero-shot and translated glosses with an LLM judge
This step is not required for the dataset itself. It lets an LLM (`gpt-5.6-terra`, set via `MODEL` in the script; requires `OPENAI_API_KEY`) compare, for the same word sense, the zero-shot gloss (Step 4) and the WordNet-sourced translated gloss (Step 3). Run:
```bash
python src/06_judge_glosses.py
```
The judge sees both glosses together with what LOD says about the Luxembourgish sense: the English, German and French translations, the LOD example sentence and all senses of the word. The example sentence and the German and French translations are needed because a gloss that defines the English translation word, instead of the Luxembourgish word, would look correct against the English translation alone (e.g. *Kierzung* "cut", a reduction, glossed as cutting something).

For each gloss separately, the judge checks the following error categories, the typical errors of zero-shot glosses. For each, it says whether the gloss makes this error and, if so, explains it in one sentence. Grammar, spelling and style of the Luxembourgish are not evaluated.

| Category | Error |
|---|---|
| `wrong_sense` | defines another sense of the Luxembourgish word |
| `translation_sense` | defines a meaning of the translation (e.g. the English word) that the Luxembourgish word does not have in this sense |
| `unrelated_meaning` | describes a meaning the word does not have at all |
| `wrong_pos` | does not fit the part of speech |
| `too_broad` | too general to identify the concept |
| `too_narrow` | restricted so much that common uses (such as the example sentence) are excluded |
| `usage_specific` | describes particular usages within the sense (typical objects, contexts, purposes, "often"/"especially") instead of its general meaning |
| `extraneous_content` | encyclopedic information, typical uses or other content that does not belong in a definition |
| `factual_error` | states something false |
| `circular` | uses the word itself or a word of the same family |
| `unclear_meaning` | part of the gloss does not make sense, or a word distorts the definition |

The judge also labels each gloss as `correct` or `incorrect` (a minor problem does not make a gloss incorrect), describes the difference between the two glosses in one sentence, and states which gloss it prefers (`both` if they are equally good, `neither` if neither is acceptable) with a one-sentence reason. The judge is blind: it does not know which gloss is which, and their order is randomised per sense to avoid position bias.

The script judges a random sample of up to 1,000 senses that appear in both `output/zero_shot_generated_glosses.csv` and `output/multilingual_definitions_translated.csv` (`N_SAMPLES`, sampled with a fixed `SEED`). It writes `output/gloss_comparison_results.csv` with, next to the word, its sense, the LOD context and both glosses (and, for the translated gloss, the WordNet definition it was translated from in `wn_definition`, the WordNet it comes from in `wn_language`, and the similarity of the Step 2 alignment in `wn_similarity`):
- `ZS_<category>` and `trans_<category>` (True/False) and `ZS_<category>_why` and `trans_<category>_why` (the explanation, empty if there is no error) for each error category;
- `label_ZS`, `label_trans`, `difference`, `preferred` (`zero-shot`, `translated`, `both` or `neither`), `preference_reason` and `zs_shown_first`.

In the explanations, the judge's "Gloss A"/"Gloss B" are replaced by "the zero-shot gloss"/"the translated gloss".


### Experiment: made-up words
`src/experiments/exp_nonce_words.py` tests whether the model defines words that do not exist: 100 made-up Luxembourgish-looking words and 100 real control words, glossed with a bare prompt (word and part of speech only), with and without the option to answer `UNKNOWN`. It uses the same model and API cache as the main pipeline (prompt: `zero_shot_prompt` in `src/utils/zero_shot_prompt.py`), needs the LOD XML, and writes its results to `output/experiments/` (main output: `nonce_summary.csv`). Real words that get a definition are judged `correct` (any real sense), `other_sense` or `incorrect` by an LLM judge.

Run it with `python src/experiments/exp_nonce_words.py`. It only writes its word list to `output/experiments/nonce_words.csv` on the first run and queries the model on the second run: in between, check the made-up words by hand (the column `closest_real_word` helps) and delete rows that are real words. It sends up to 8 requests in parallel.

`python src/experiments/analyze.py` writes the result tables of this experiment and of Step 6 to `output/experiments/analysis/tables.md`, and lists the Step 6 judge's findings in `step6_zero_shot_errors.md` and `step6_translated_preferred.md`.


### Caching of API calls
Steps 3, 4 and 6 cache every OpenAI response in `cache/openai_responses.jsonl`, keyed by the full request (model, parameters and prompt). A response is saved as soon as it arrives, so if a script stops, re-running it only calls the API for the missing requests. If an input or prompt changes, only the affected requests are sent again. To force requests to be re-run, delete their lines from the cache file, or delete the whole file to re-run everything.