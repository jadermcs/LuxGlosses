"""Analysis of the experiment on made-up words and of Step 6.

Reads output/experiments/nonce_results.csv and output/gloss_comparison_results.csv (Step 6), if
present, and writes to output/experiments/analysis/:

  tables.md                       all result tables, in Markdown (for the paper)
  step6_zero_shot_errors.md       zero-shot errors found by the Step 6 judge, by category
  step6_translated_preferred.md   pairs where the translated gloss is preferred, with the reason

Run:  python src/experiments/analyze.py
"""
import os

import pandas as pd

from common import sense_label

EXP = "output/experiments"
ANALYSIS_DIR = os.path.join(EXP, "analysis")
STEP6_FILE = "output/gloss_comparison_results.csv"


def path(name):
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    return os.path.join(ANALYSIS_DIR, name)


def read(name):
    p = name if os.path.sep in name else os.path.join(EXP, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def pct(x):
    return f"{100 * x:.1f}%"


def md(df, floatfmt=None):
    df = df.copy()
    if floatfmt:
        for c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].map(floatfmt)
    return df.to_markdown()


# ---------------------------------------------------------------- sections

def step6(out):
    df = read(STEP6_FILE)
    if df is None:
        return
    out.append("## Step 6: zero-shot vs translated glosses (pairwise judge)\n")
    out.append(f"{len(df)} pairs.\n\n"
               f"- zero-shot gloss correct: {pct((df['label_ZS'] == 'correct').mean())}\n"
               f"- translated gloss correct: {pct((df['label_trans'] == 'correct').mean())}\n")
    out.append("Labels (rows: zero-shot, columns: translated):\n\n" +
               md(pd.crosstab(df["label_ZS"], df["label_trans"], margins=True)) + "\n")
    pref = df["preferred"].value_counts()
    out.append("Preference:\n\n" + pref.to_frame("n").assign(share=(pref / pref.sum()).map(pct)).to_markdown() + "\n")
    t = pd.crosstab(df["zs_shown_first"].map({True: "zero-shot shown as A", False: "zero-shot shown as B"}),
                    df["preferred"], normalize="index")
    out.append("Position bias (preference by which gloss was shown first):\n\n" + md(t, pct) + "\n")
    t = df.assign(zs=df["label_ZS"] == "correct", tr=df["label_trans"] == "correct",
                  hint=~df["en_definition"].isna()).groupby("hint")[["zs", "tr"]].mean()
    t.index = t.index.map({True: "LOD hint", False: "no LOD hint"})
    t.columns = ["zero-shot correct", "translated correct"]
    out.append("By whether LOD has a sense hint:\n\n" + md(t, pct) + "\n")

    # Error categories (judge v3): columns ZS_<category> / trans_<category>
    cats = [c[len("ZS_"):] for c in df.columns if c.startswith("ZS_") and not c.endswith("_why")]
    if cats:
        t = pd.DataFrame({"zero-shot": [df[f"ZS_{c}"].mean() for c in cats],
                          "translated": [df[f"trans_{c}"].mean() for c in cats],
                          "zero-shot (n)": [int(df[f"ZS_{c}"].sum()) for c in cats],
                          "translated (n)": [int(df[f"trans_{c}"].sum()) for c in cats]}, index=cats)
        t.index.name = "error category"
        out.append("Share of glosses with each error (judge sees the LOD example sentence and the German and "
                   "French translations):\n\n" + md(t, pct) + "\n")
        any_zs = df[[f"ZS_{c}" for c in cats]].any(axis=1)
        any_tr = df[[f"trans_{c}" for c in cats]].any(axis=1)
        out.append(f"Glosses with at least one error: zero-shot {pct(any_zs.mean())}, translated {pct(any_tr.mean())}\n")
        with open(path("step6_zero_shot_errors.md"), "w") as f:
            f.write("# Zero-shot errors found by the judge, by category\n")
            for c in cats:
                rows = df[df[f"ZS_{c}"]]
                f.write(f"\n## {c} ({len(rows)})\n\n")
                for r in rows.itertuples():
                    f.write(f"- **{r.lemma}** ({sense_label(r.en_word, r.en_definition)}; example: "
                            f"*{str(r.sentence).strip()}*)  \n  zero-shot: {r.gloss_ZS}  \n  translated: "
                            f"{r.gloss_trans}  \n  {getattr(r, f'ZS_{c}_why')}\n")
    lines = [f"- **{r.lemma}** ({sense_label(r.en_word, r.en_definition)}): {r.preference_reason}"
             for r in df[df["preferred"] == "translated"].itertuples()]
    with open(path("step6_translated_preferred.md"), "w") as f:
        f.write(f"# Pairs where the translated gloss is preferred ({len(lines)})\n\n" + "\n".join(lines) + "\n")


def nonce(out):
    res = read("nonce_results.csv")
    out.append("## Made-up words\n")
    if res is None:
        out.append("Not run yet: check output/experiments/nonce_words.csv, then run exp_nonce_words.py again.\n")
        return
    t = res.pivot_table(index="type", columns="condition", values="gives_definition")
    out.append("Share of responses that give a definition (made-up words: hallucination rate; real words: "
               "1 - false abstention rate):\n\n" + md(t, pct) + "\n")
    out.append("By part of speech:\n\n" +
               md(res.pivot_table(index=["type", "pos"], columns="condition", values="gives_definition"), pct) + "\n")
    real = res[(res["type"] == "real") & res["gives_definition"]]
    if len(real):
        out.append("Real words with a definition, judged correct (any sense):\n\n" +
                   md(real.groupby("condition")["label"].apply(lambda s: (s == "correct").mean()).to_frame("correct"), pct) + "\n")


def main():
    out = ["# Limitations of zero-shot Luxembourgish glosses: results\n",
           "All labels come from the LLM judge (the same model as the generator).\n"]
    nonce(out)
    step6(out)
    with open(path("tables.md"), "w") as f:
        f.write("\n".join(out))
    print(f"\nWrote {path('tables.md')}")


if __name__ == "__main__":
    main()
