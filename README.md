# Does rewording change BERT's decision or the evidence highlighted for it?

**WCCI-26-DL(NL)-01 • Research implementation and pilot**  
This package follows the two-branch sketch. The teacher is a BERT classifier. One branch calls it directly with Integrated Gradients (IG) and exact phrase-level Shapley attribution. The other trains LightGBM to imitate its scores, then explains that student with native TreeSHAP. No LIME is needed.

Start with [PILOT.md](PILOT.md) for the evidence and [EXPERIMENT.md](EXPERIMENT.md) for the larger study. The included results are preliminary. All paths below are relative to the project directory.

## QQP and PAWS-Wiki datasets

The [data folder](data/README.md) contains the PAWS-Wiki labeled splits and direct downloads for GLUE Quora Question Pairs (QQP). From the project root, run the following command to download QQP and verify all six Parquet files without downloading BERT.

```bash
python data/download.py
```

For [Step 2](STEP2.md) alone, use `python data/download.py --validation-only`. The GLUE QQP test labels are hidden. Use QQP validation for labeled development and keep PAWS test separate for final evaluation.

## Inspect the completed pilot in one command

Run `python inspect_results.py` using Python 3.12. This summary needs only the Python standard library. The CSVs open in spreadsheet applications.

## Reproduce the model run

Use a fresh Python 3.12 environment on Linux with internet access. The pilot ran on CPU with Torch 2.6.0+cpu. The PyTorch CPU index avoids large GPU libraries. For CUDA, install the matching Torch build first instead. LightGBM may require the operating system OpenMP runtime. The scripts use a GPU automatically when available.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=4
python fetch.py
python train.py --run pilot
export OMP_NUM_THREADS=3
python study.py --run pilot --out replication
python symmetry.py results/replication
python swap_explanations.py results/replication
python swap_explanations.py results/replication --refine --steps 64
python summarize.py results/replication
python inspect_results.py results/replication
python check.py
```

The last command tests the mathematical helpers and the integrity of the bundled pilot. Model training can vary across devices and library builds. Use new names for subsequent training and study outputs. An interrupted run may leave an incomplete directory. For a larger run use `python fetch.py --model base`, then e.g. `python train.py --model base --run base42 --limit 0 --epochs 3 --batch 16 --lr 0.00002 --seed 42`. Run study.py with that run name and a fresh output name. Increasing model size does not create a new evaluation set. Prepare reviewed edits first.

## Data and two study arms

1. fetch.py pins sources on Hugging Face. QQP comes from [GLUE](https://huggingface.co/datasets/nyu-mll/glue), PAWS-Wiki from [labeled_final](https://huggingface.co/datasets/google-research-datasets/paws). Follow the providers' terms. The [compact BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) is a two-layer checkpoint. train.py filters out QQP training pairs sharing an exact normalized sentence with the specified evaluation splits and removes duplicate unordered pairs. It trains on 16,000 shuffled remaining pairs for two epochs. Near duplicates may survive.
2. **Whole-pair order** uses 500 random validation examples per dataset, excluding the 16 selected source row numbers. The same two sentences appear in both orders. This is a symmetry control for a symmetric task. It does not rewrite a sentence. Training examples longer than 128 tokens are truncated. At evaluation the pilot uses all tokens up to the BERT limit and rejects longer inputs.
3. **Controlled edits** use 16 hand-specified examples for checking the code path. The study rewrites only the first sentence, holding the second fixed. These edits were selected for convenience, have no independent human approval, and cannot support population-level conclusions. No PAWS test predictions were used. The pilot is on validation data.

## Review and add edits

`python review.py --output review.csv` creates a blind form using the locally fetched corpora. Give separate copies to two reviewers. Do not show them predictions or attributions. Each row of edits.json is [dataset, zero-based row in the filtered validation split, whitespace word boundaries, edit family, replacements by original phrase ID, new order of original IDs]. An empty order means identity. For example, cuts [2,4] mean words 0–1, 2–3, and the remainder. Put punctuation inside a phrase. Each edit uses a one-to-one map of 3–10 nonempty chunks. Put a many-word paraphrase in one matched chunk. Exclude cases with ambiguous role mappings and record coverage. This pilot does not implement arbitrary many-to-many alignment.

Rate score_forward (does the original support the rewrite?) and score_backward (does the rewrite support the original?) from 0 = clearly no through 2 = uncertain to 4 = clearly yes. For questions, consider whether the same answers satisfy both. Set facts to same, changed or unclear. Mark valid and alignment_ok as yes, no or unsure. Check names, quantities, roles, polarity, intent, and the relationship to the other sentence. Keep row IDs and source text intact.

```bash
python review.py --forms reviewer1.csv reviewer2.csv --output approved.json
python study.py --run pilot --out reviewed --edits approved.json
python summarize.py results/reviewed
```

The review tool combines ratings into provisional fuzzy advice. Only unanimous valid, fact-preserving and aligned cases pass. Review disputes separately. Save every exclusion. Ratings and expert approval from the same people cannot independently validate the fuzzy rules. Use a separate blinded panel to evaluate their utility. The pilot runs the two model branches on unreviewed candidates to verify execution. Never mark its results human-validated.

## What the files mean

- results/pilot_final/report.json contains training settings, student fidelity on 1,000 audited pairs and aggregate rewrite diagnostics. edits.csv has one row per rewrite. attributions.json stores the direct phrase arrays in surface order, their mapping, and each student attribution vector with a final intercept. TreeSHAP values sum with the intercept to the raw regression score. An absent tree_overlap means the screening conditions failed.
- symmetry.csv records paired scores and labels. swap_ig.csv tracks the original first sentence when it moves to second place. max_error is the worse IG completeness residual. overlap is a signed distribution comparison. signed_top2 is the fraction of the two strongest WordPieces that also agree in sign. Token identity is checked before matching. Punctuation participates. inspect_results.py requires unchanged predictions and residuals at most 0.01 for that analysis.
- diagnostics.json contains exploratory averages and percentile intervals by source pair. A one-example group can have an artificially zero-width interval. Use these to inspect computation only. Repeated variants of the same source must remain together.
- The audit metrics are per example. The study summary is per candidate. summarize.py gives equal weight to each original pair. Predictions use a 0.50 boundary and the score always targets class 1. The direct branch holds the companion sentence and special tokens fixed. All edits use a masked-word reference, plus an attended PAD-token sensitivity check. These replacements can be unnatural. Re-run with other justified references before interpreting a pattern.
