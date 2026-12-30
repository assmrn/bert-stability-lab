# Step 2 • Controlled paraphrase generation

**Question.** If we change only the wording, only the order, or both in the *same* sentence, which change affects the later stability measures? The previous 16 manual examples each cover a different source. This extension creates matched variants, with no calls to the classifier or explainers.

## Example

| Condition | Sentence A |
| --- | --- |
| Original | What would happen if Earth had two moons? |
| Wording only | What would occur if Earth had two moons? |
| Order only | If Earth had two moons, what would happen? |
| Both | If Earth had two moons, what would occur? |

This illustrative example runs in the unit tests. Each version is paired with the same sentence B. All three rewrites share the same original phrase boundaries. The mapping follows “if Earth had two moons” across positions. Compare the three changes relative to the same original. Group analyses by source and report complete sets separately from individual edits. Moving a clause may also require a comma and a case change.

## What ran

The validation splits in [fetch.py](fetch.py) yielded the following development counts. [Machine-readable results](step2_results.json) include exact exclusions and output digests.

| Corpus | Input pairs | Sources with generated edits | Generated candidates | Sources with all three variants | Additional retrieved candidates |
| --- | ---: | ---: | ---: | ---: | ---: |
| QQP | 40,430 | 2,866 | 3,144 | 139 | 11 |
| PAWS-Wiki | 8,000 | 151 | 205 | 27 | 229 |

**Generation.** [perturb.py](perturb.py) attempts one template family per source. It moves trailing conditions in selected questions and moves time phrases in simple PAWS statements. It combines those operations with wording changes where possible. For dates this means “in 2001” versus “in the year 2001”. It also supports context-specific substitutions and a narrow active-to-passive template for agency questions. The program checks the source, nonempty phrase mappings, terminal punctuation, selected quantifiers, negation, modal words and numbers. Order-only edits must preserve word counts. [step2.py](step2.py) skips pilot indices, discards groups where a version duplicates B after token normalization, and retains the first eligible A per normalized source in each corpus. Any template can still change the intended meaning or sound awkward.

**Retrieval.** [step2_graph.py](step2_graph.py) looks for three actual labeled pairs in the same validation split. Given A and B, find Z with an observed positive A–Z label and the same observed label for Z–B and A–B. This works even when A–B is negative. The procedure skips conflicting edge labels and requires a short internal phrase replacement or an exact block move. It uses the first qualifying example per source after excluding generated sources. This yields a separate, label-selected comparison set. No missing label is inferred. The stored labels can be noisy and are not independent human validation of the system. Do not estimate performance on unseen data from this set.

## Is fuzzy logic useful for selection?

We tested whether surface similarity could replace the two label checks in retrieval. Among 335 aligned PAWS triples before checking label values, 16 changed the pair label. The 16 cases involve only six distinct unordered source–rewrite pairs. The checks below are alternatives applied to the same pool.

| Screening rule | Passed | Label-consistent passes | Label changes missed |
| --- | ---: | ---: | ---: |
| No additional filter | 335 | 319 | 16 |
| Fixed overlap thresholds | 331 | 315 | 16 |
| Fuzzy overlap | 329 | 313 | 16 |
| Ordered capitalized and numeric spans | 249 | 246 | 3 |

Both overlap checks use multiset Dice overlap for words and adjacent word pairs, plus exact agreement on the protected items. Fixed thresholds are 0.85 and 0.50. Fuzzy membership rises linearly from 0.70 to 1 for words and 0.20 to 0.80 for word pairs. The product must reach 0.50. These are illustrative choices. On QQP all 20 eligible triples had consistent labels, so that sample cannot test false acceptance of label changes. The separate full-split diagnostic in the JSON uses original pairs, not generated candidates.

For a concrete failure, look up PAWS filtered validation rows 3896, 1569 and 6275. Moving part of a name changes who is the father and who is the grandfather. Both overlap measures equal 1. The extra capital/number check was designed after inspecting failures. It flags 13 of 16 changes but also 73 of 319 consistent cases. We report it in the audit for retrieved items only. Test it on fresh data before using it as a filter. **Neither fuzzy scores nor this extra check decide human approval.** This pilot does not test every possible fuzzy or CWW method.

## Run and review

Use Python 3.12 with the existing project environment. Generation alone requires pyarrow. Put the two pinned validation Parquets in data/ as in fetch.py. To fetch just those files in a fresh checkout, run the first command below. No training or model weights are needed for generation.

```bash
python -c 'from fetch import fetch, QQP, PAWS
for ds, root in [("qqp", QQP), ("paws", PAWS)]:
    fetch((ds+"_validation.parquet", root+"validation-00000-of-00001.parquet"))'
python step2.py --out runs/step2 --per-bucket 5 --seed 41
python -m unittest -v check test_step2
```

The tests use the existing project dependencies. The integration test skips if either split is missing. It regenerates the counts, reconstructs every candidate with the existing alignment code and tests the review interface using synthetic judgments in a temporary folder.

- bank.json contains generated edits. observed.json contains retrieved edits. The two graph JSON files contain source and evidence row indices. They use zero-based indices after removing empty pairs. sample.json contains the 65 unreviewed edits in the default panel. The files are for development only.
- Give one CSV to each of two independent reviewers. The same candidates appear in different orders without scores, labels or method names. Sampling is by available family, up to five sources per bucket per corpus. It avoids exact shared normalized sentences across sampled groups within each dataset. It does not eliminate near duplicates.
- Fill the final five columns with yes, no or unsure. **equivalent** asks whether source and rewrite mean the same in both directions, including roles, polarity, times and quantities. For questions, would the same answers satisfy both? **natural** asks whether the rewrite reads naturally, ignoring dataset punctuation spacing. **alignment** asks whether the numbered chunks correspond. Count source chunks from zero, read order from left to right. **original_pair** asks whether source and fixed are paraphrases. **new_pair** asks the same for rewrite and fixed. A no/no combination can be valid. Keep the other fields unchanged.

```bash
python step2_review.py runs/step2 reviewer_A.csv reviewer_B.csv --out runs/reviewed
```

Use the paths of the completed forms. The program reconstructs the sample, verifies all rows and exports audit.json with disagreement counts and reasons. It conservatively requires two matching, definite reviews, three positive quality checks, and unchanged pair labels agreeing with the source dataset. Resolve disputed cases separately. approved.json contains individual approvals. complete.json includes only complete approved three-edit sets. Both use the original six-field edit format. Never evaluate an unreviewed bank as if it were approved. For the matched study use only a nonempty complete.json and the original source as the fourth condition.

## Limits and next comparison

This development run measures coverage, reproducibility and screen failures. Human acceptance, comparative quality and downstream stability are open. Most questions have no matching template and 2,066 generated QQP sources use the same “Why” expansion. A PAWS date expansion is a different manipulation from a QQP synonym. Keep families and datasets separate. The templates and heuristic spans were developed on validation examples. No PAWS test examples were used.

For a fair next test, freeze the rules. On fresh examples assign the same original pairs and equal candidate budgets to the template method and a baseline such as unconstrained paraphrasing. Hide method and model outputs from reviewers. Report valid requested edits per attempted source, complete sets per source, disagreement, abstention, time per approved edit and uncertainty clustered by source. Keep unsupported inputs in the denominator. Record any later model flips even if inconvenient. There is no evidence yet that either generator wins.

## Research basis

- [CheckList, ACL 2020](https://aclanthology.org/2020.acl-main.442/) motivates testing one expected invariant at a time.
- [Semantically Equivalent Adversarial Rules, ACL 2018](https://aclanthology.org/P18-1079/) motivates repeatable replacement rules. Our hand-defined rules do not search for classifier failures.
- [Finding Friends and Flipping Frenemies, Findings of EMNLP 2020](https://aclanthology.org/2020.findings-emnlp.426/) motivates using a graph of labeled pairs. Here all three edges must actually be present.
- [PAWS, NAACL 2019](https://aclanthology.org/N19-1131/) motivates challenging word-overlap heuristics.

These are adaptations. We did not implement a neural paraphrase model or reproduce the papers' training experiments.
