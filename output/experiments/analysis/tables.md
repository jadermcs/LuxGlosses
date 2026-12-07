# Limitations of zero-shot Luxembourgish glosses: results

All labels come from the LLM judge (the same model as the generator).

## Made-up words

Share of responses that give a definition (made-up words: hallucination rate; real words: 1 - false abstention rate):

| type   | abstain   | forced   |
|:-------|:----------|:---------|
| nonce  | 46.0%     | 100.0%   |
| real   | 93.0%     | 100.0%   |

By part of speech:

|                    | abstain   | forced   |
|:-------------------|:----------|:---------|
| ('nonce', 'ADJ')   | 55.0%     | 100.0%   |
| ('nonce', 'SUBST') | 38.0%     | 100.0%   |
| ('nonce', 'VRB')   | 53.3%     | 100.0%   |
| ('real', 'ADJ')    | 95.0%     | 100.0%   |
| ('real', 'SUBST')  | 94.0%     | 100.0%   |
| ('real', 'VRB')    | 90.0%     | 100.0%   |

Real words with a definition, judged correct (any sense):

| condition   | correct   |
|:------------|:----------|
| abstain     | 80.6%     |
| forced      | 76.0%     |

## Step 6: zero-shot vs translated glosses (pairwise judge)

500 pairs.

- zero-shot gloss correct: 94.0%
- translated gloss correct: 76.8%

Labels (rows: zero-shot, columns: translated):

| label_ZS   |   correct |   incorrect |   All |
|:-----------|----------:|------------:|------:|
| correct    |       363 |         107 |   470 |
| incorrect  |        21 |           9 |    30 |
| All        |       384 |         116 |   500 |

Preference:

| preferred   |   n | share   |
|:------------|----:|:--------|
| zero-shot   | 318 | 63.6%   |
| translated  |  93 | 18.6%   |
| both        |  82 | 16.4%   |
| neither     |   7 | 1.4%    |

Position bias (preference by which gloss was shown first):

| zs_shown_first       | both   | neither   | translated   | zero-shot   |
|:---------------------|:-------|:----------|:-------------|:------------|
| zero-shot shown as A | 14.4%  | 1.6%      | 14.0%        | 70.0%       |
| zero-shot shown as B | 18.3%  | 1.2%      | 23.0%        | 57.6%       |

By whether LOD has a sense hint:

| hint        | zero-shot correct   | translated correct   |
|:------------|:--------------------|:---------------------|
| no LOD hint | 92.9%               | 77.7%                |
| LOD hint    | 96.6%               | 74.7%                |

Share of glosses with each error (judge sees the LOD example sentence and the German and French translations):

| error category     | zero-shot   | translated   |   zero-shot (n) |   translated (n) |
|:-------------------|:------------|:-------------|----------------:|-----------------:|
| wrong_sense        | 2.8%        | 6.0%         |              14 |               30 |
| translation_sense  | 1.4%        | 4.6%         |               7 |               23 |
| unrelated_meaning  | 0.0%        | 4.2%         |               0 |               21 |
| wrong_pos          | 0.4%        | 2.6%         |               2 |               13 |
| too_broad          | 0.8%        | 5.8%         |               4 |               29 |
| too_narrow         | 6.8%        | 16.2%        |              34 |               81 |
| usage_specific     | 17.2%       | 13.2%        |              86 |               66 |
| extraneous_content | 5.8%        | 7.0%         |              29 |               35 |
| factual_error      | 0.2%        | 1.2%         |               1 |                6 |
| circular           | 0.8%        | 7.8%         |               4 |               39 |
| unclear_meaning    | 0.6%        | 1.4%         |               3 |                7 |

Glosses with at least one error: zero-shot 27.8%, translated 50.2%
