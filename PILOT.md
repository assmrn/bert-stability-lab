# When the wording changes, what stays stable?

We trained a two-layer BERT on 16,000 QQP examples and ran three checks. The following numbers are measured development results from one training seed. This is a pipeline demonstration. Independent annotation, larger models and replication are still needed.

## 1. Same words, two orders

If A means the same thing as B, B also means the same thing as A. We tested both orders on 500 QQP and 500 PAWS-Wiki validation pairs. We held the model and 0.50 classification threshold fixed.

| Observation | QQP | PAWS-Wiki |
|---|---:|---:|
| Original accuracy | 77.2% | 47.2% |
| Reversed accuracy | 77.2% | 47.0% |
| Label changes | 42/500 (8.4%) | 33/500 (6.6%) |
| Correct to wrong | 21 | 17 |
| Wrong to correct | 21 | 16 |
| Pairs keeping their label | 458 | 467 |
| Neither of the two strongest signed token contributions matched | 32/458 | 42/467 |
| Mean signed attribution overlap | 0.766 | 0.845 |

**Why individual comparisons matter.** On QQP, 21 lost correct answers were offset by 21 newly correct ones. Aggregate accuracy concealed all 42 changes. For the explanation rows, we tracked the same sentence before and after it moved, using IG on the class-1 score. We matched the same WordPiece at the same within-sentence index with the same direction of influence. A sign reversal counts as a mismatch. All 925 same-label cases passed the 0.01 numerical tolerance after extra integration steps where needed. These are token-level results for one side of the pair. Word order within that sentence stayed fixed.

## 2. Same idea, different location

A separate set of 16 selected source pairs has one candidate rewrite each. These are unreviewed engineering examples. The classifier changed its label on 1/16, when “deadliest” became “most lethal” in a question about a battle. Its score moved from 0.611 to 0.443. Verify meaning independently before counting such a case as a robustness failure.

In a question about activities in Hong Kong, moving the location to the front changed BERT’s score from 0.745 to 0.739. The most influential phrase also moved to the front. IG overlap was 0.472 by position and 0.971 when the same phrase was compared across positions. A low position-only score can reflect how the comparison is built.

| Average over four reordered examples with stable labels | Position only | Matched phrases | All random alignments, averaged |
|---|---:|---:|---:|
| Integrated Gradients | 0.585 | 0.949 | 0.660 |
| Exact phrase Shapley | 0.565 | 0.934 | 0.610 |

Results describe this small hand-selected set. Manual phrase boundaries, score normalization, masking, position, sign and near-ties all affect overlap. Comparing positions is a deliberately weak diagnostic. A stronger study must also beat a lexical matching baseline and include meaning-changing controls. In particular, stability on PAWS can coexist with poor classification accuracy.

## 3. Is the copy good enough?

The LightGBM student learned from 3,000 BERT predictions with eight simple linguistic features. On the 500 examples per dataset its label agreement with BERT was 70.8% on QQP and 61.6% on PAWS. The corresponding majority-label references were 58.6% and 70.6%. These references describe the most frequent BERT label on the evaluation set. The student improved score error over the training-median baseline on both datasets, but performed poorly on PAWS labels.

Only two QQP rewrite comparisons and zero PAWS comparisons passed the exploratory screening conditions. TreeSHAP is informative about this student. The available evidence is too weak to generalize its explanations to BERT.

## What we would submit after replication

A controlled evaluation of how much *apparent* instability is explained by sentence ordering, phrase alignment, choice of explanation reference and surrogate errors. Test whether the residual effect persists under matched meaning-preserving transformations. The falsifiable alternative is that careful alignment and controls explain most apparent differences. Report either outcome. See EXPERIMENT.md for the proposed tests.
