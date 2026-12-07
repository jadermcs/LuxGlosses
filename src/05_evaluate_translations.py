from evaluate import load
import pandas as pd

ANNOTATIONS_FILE = "output/translation_annotations.csv"
ANNOTATOR = "Fred"  # set to None to use the annotations of all annotators
METRICS_FILE = "output/translation_metrics.csv"

# Post-edited translations: 'lux_definition' (machine translation) and 'necessary_edits' (post-edit)
data = pd.read_csv(ANNOTATIONS_FILE, dtype=str, keep_default_na=False)
if ANNOTATOR is not None:
    data = data[data['annotator'] == ANNOTATOR]
data = data[data['necessary_edits'].str.strip() != '']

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

