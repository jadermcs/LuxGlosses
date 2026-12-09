from evaluate import load
import pandas as pd

ANNOTATIONS_FILE = "output/translation_annotations.csv"
ANNOTATOR = "Fred"  # set to None to use the annotations of all annotators
METRICS_FILE = "output/translation_metrics.csv"

# Post-edited translations: 'lux_definition' (machine translation) and 'necessary_edits' (post-edit)
with open(ANNOTATIONS_FILE, encoding="utf-8-sig") as f:
    header = f.readline()
sep = ";" if header.count(";") > header.count(",") else ","  # Excel may save with semicolons
data = pd.read_csv(ANNOTATIONS_FILE, sep=sep, dtype=str, keep_default_na=False, encoding="utf-8-sig")
if ANNOTATOR is not None:
    data = data[data['annotator'] == ANNOTATOR]
for col in ['lux_definition', 'necessary_edits', 'done']:
    data[col] = data[col].str.strip()

# Only rows marked in 'done' count: in all others, 'necessary_edits' is still the unchecked machine translation
done = data['done'] != ''
forgotten = data[~done & (data['necessary_edits'] != data['lux_definition'])]
if len(forgotten):
    print(f"Warning: {len(forgotten)} edited rows are not marked as done and are ignored:", ", ".join(forgotten['code']))
empty = data[done & (data['necessary_edits'] == '')]
if len(empty):
    print(f"Warning: {len(empty)} rows marked as done have no translation and are ignored:", ", ".join(empty['code']))
data = data[done & (data['necessary_edits'] != '')]
if data.empty:
    raise SystemExit(f"No rows are marked as done in {ANNOTATIONS_FILE}.")

ter = load("ter")
bleu = load("bleu")
chrf = load("chrf")

results = ter.compute(predictions=data['lux_definition'].tolist(),
                      references=data['necessary_edits'].tolist())

bleu_results = bleu.compute(predictions=data['lux_definition'].tolist(),
                           references=data['necessary_edits'].tolist())

chrf_results = chrf.compute(predictions=data['lux_definition'].tolist(),
                            references=data['necessary_edits'].tolist(),
                            char_order=6,
                            word_order=2,
                            beta=2)
print("Number of samples:", len(data))
print("Acceptance Ratio:", sum(data["lux_definition"]==data['necessary_edits'])/len(data))
print("BLEU:", bleu_results)
print("chrf++:", chrf_results)
print("TER:", results)
print("Length ratio:", sum(data["lux_definition"].str.split().str.len())/sum(data['necessary_edits'].str.split().str.len()))

# Store the metrics (overwritten on every run)
metrics = pd.DataFrame([{
    "annotator": ANNOTATOR if ANNOTATOR is not None else "all",
    "n_samples": len(data),
    "acceptance_ratio": sum(data["lux_definition"] == data['necessary_edits']) / len(data),
    "bleu": bleu_results["bleu"],
    "chrf++": chrf_results["score"],
    "ter": results["score"],
    "length_ratio": sum(data["lux_definition"].str.split().str.len()) / sum(data['necessary_edits'].str.split().str.len()),
}])
metrics.to_csv(METRICS_FILE, index=False)
print(f"Saved metrics to {METRICS_FILE}")

