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

1000 pairs.

- zero-shot gloss correct: 99.5%
- translated gloss correct: 90.6%

Labels (rows: zero-shot, columns: translated):

| label_ZS   |   correct |   incorrect |   All |
|:-----------|----------:|------------:|------:|
| correct    |       902 |          93 |   995 |
| incorrect  |         4 |           1 |     5 |
| All        |       906 |          94 |  1000 |

Preference:

| preferred   |   n | share   |
|:------------|----:|:--------|
| zero-shot   | 627 | 62.7%   |
| translated  | 212 | 21.2%   |
| both        | 160 | 16.0%   |
| neither     |   1 | 0.1%    |

Position bias (preference by which gloss was shown first):

| zs_shown_first       | both   | neither   | translated   | zero-shot   |
|:---------------------|:-------|:----------|:-------------|:------------|
| zero-shot shown as A | 14.5%  | 0.0%      | 16.4%        | 69.1%       |
| zero-shot shown as B | 17.4%  | 0.2%      | 25.8%        | 56.6%       |

By whether LOD has a sense hint:

| hint        | zero-shot correct   | translated correct   |
|:------------|:--------------------|:---------------------|
| no LOD hint | 99.4%               | 92.5%                |
| LOD hint    | 99.7%               | 87.5%                |

Share of glosses with each error (judge sees the LOD example sentence and the German and French translations):

| error category     | zero-shot   | translated   |   zero-shot (n) |   translated (n) |
|:-------------------|:------------|:-------------|----------------:|-----------------:|
| wrong_sense        | 0.2%        | 1.7%         |               2 |               17 |
| translation_sense  | 0.1%        | 2.0%         |               1 |               20 |
| unrelated_meaning  | 0.0%        | 0.6%         |               0 |                6 |
| wrong_pos          | 0.0%        | 0.5%         |               0 |                5 |
| too_broad          | 0.2%        | 5.6%         |               2 |               56 |
| too_narrow         | 5.3%        | 14.0%        |              53 |              140 |
| usage_specific     | 21.5%       | 16.3%        |             215 |              163 |
| extraneous_content | 5.0%        | 9.3%         |              50 |               93 |
| factual_error      | 0.1%        | 1.7%         |               1 |               17 |
| circular           | 0.9%        | 5.4%         |               9 |               54 |
| unclear_meaning    | 0.1%        | 0.9%         |               1 |                9 |

Glosses with at least one error: zero-shot 25.8%, translated 41.2%
