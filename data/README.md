# QQP and PAWS-Wiki

The lab uses English sentence pairs. Click a count to access that split, or run the command below to prepare all six files. Each count is the number of pairs.

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Quora Question Pairs (GLUE) | [363,846](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/train-00000-of-00001.parquet) | [40,430](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/validation-00000-of-00001.parquet) | [390,965](https://huggingface.co/datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/test-00000-of-00001.parquet) |
| PAWS-Wiki (labeled final) | [49,401](paws_train.parquet) | [8,000](paws_validation.parquet) | [8,000](paws_test.parquet) |

PAWS-Wiki files are included here. QQP links download from the pinned GLUE release on Hugging Face. Quora describes [non-commercial use](https://www.forbes.com/sites/quora/2017/01/30/data-at-quora-first-quora-dataset-release-question-pairs/) and the [PAWS authors discuss restrictions on redistributing QQP text](https://github.com/google-research-datasets/paws#paws-qqp). We keep the QQP question text local.

## Get the files

From the repository root with Python 3.11 or newer, run the following command. Only the Python standard library is needed. The three QQP files total about 74 MB.

```bash
python data/download.py
```

- For [Step 2](../STEP2.md), run `python data/download.py --validation-only`. This fetches about 3.7 MB of QQP data on a fresh clone.
- To verify all six files offline, run `python data/download.py --check`. Verification compares byte counts and SHA-256 digests against [manifest.json](manifest.json). The script stops on a mismatch and leaves existing copies untouched.
- The [original model setup](../README.md#reproduce-the-model-run) still uses `python fetch.py` for model weights and only the splits needed by the study.

If downloading manually, save the QQP files in this folder as `qqp_train.parquet`, `qqp_validation.parquet` and `qqp_test.parquet`. Keep the original row order for the study’s edit indices.

## Read a pair

With the project dependencies installed, run this from the repository root.

```python
import pyarrow.parquet as pq

for dataset in ("qqp", "paws"):
    table = pq.read_table(f"data/{dataset}_validation.parquet")
    print(dataset, table.num_rows, table.slice(0, 1).to_pylist())
```

QQP has `idx`, `question1`, `question2` and `label`. PAWS-Wiki has `id`, `sentence1`, `sentence2` and `label`. A label of 1 means a paraphrase or duplicate, and 0 means a different meaning. **QQP test has only −1 placeholders.** Do not score accuracy on it. Use the validation files for development. Reserve PAWS test for final evaluation.

## Credits

- Quora released the [question pairs](https://www.kaggle.com/datasets/quora/question-pairs-dataset). The [GLUE benchmark](https://huggingface.co/datasets/nyu-mll/glue/viewer/qqp) provides these splits.
- Google LLC provides [PAWS-Wiki](https://github.com/google-research-datasets/paws) by Zhang, Baldridge and He ([NAACL 2019](https://aclanthology.org/N19-1131/)). The three unchanged [Parquet files](https://huggingface.co/datasets/google-research-datasets/paws/viewer/labeled_final) use the [PAWS dataset license](PAWS-LICENSE.txt). This is the English Wikipedia subset.
