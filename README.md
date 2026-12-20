# german-text-classifier

Classifies German news articles by topic on the [10kGNAD](https://github.com/tblock/10kGNAD) dataset: 10,273 articles from the Austrian newspaper Der Standard, each filed under one of nine sections (Etat, Inland, International, Kultur, Panorama, Sport, Web, Wirtschaft, Wissenschaft).

Two models are scored by the same evaluation code:

1. A TF-IDF + logistic regression baseline (scikit-learn). Trained and evaluated; results are below.
2. A fine-tune of `distilbert-base-german-cased` (PyTorch + transformers). The code is written and its helpers are tested, but the training has not been run. See [Not run yet](#not-run-yet).

The baseline is there so the fine-tune has a number to beat. A fine-tune needs a GPU and several GB of dependencies; the linear model trains in a few seconds on a laptop CPU. Without a tuned baseline number there is no way to say what the transformer buys.

## How it works

```text
python -m gnad.download          data/raw/train.csv, test.csv  (SHA-256 checked)
            |
            v
      gnad.data.load_dataset     parse `label;'text'`, validate labels, map to ids
            |
     +------+----------------------------+
     v                                   v
gnad.baseline                      gnad.transformer  (not run yet)
  TF-IDF -> logistic regression      90/10 stratified train/validation split
  5-fold CV grid search on train     fine-tune, keep best epoch by validation F1
     |                                   |
     +------------+----------------------+
                  v
        gnad.metrics.evaluate    accuracy, macro F1, per-class P/R/F1, confusion matrix
                  |
                  v
   reports/<model>/metrics.json + confusion_matrix.png
                  |
                  v
        python -m gnad.report    reports/results.md (only models with a metrics.json)
```

Files in `src/gnad/`:

| File | What it does |
|---|---|
| `download.py` | Fetches the two CSV files and checks their SHA-256 digests. |
| `data.py` | Parses the 10kGNAD CSV dialect (`;` delimiter, `'` quote character), rejects malformed rows, reports class counts and train/test overlap. |
| `metrics.py` | One `evaluate` function used by both models, plus the confusion matrix plot. |
| `baseline.py` | TF-IDF + logistic regression with a cross-validated grid search. |
| `transformer.py` | DistilBERT fine-tune as a plain PyTorch loop. |
| `predict.py` | Classifies a text with the saved baseline. |
| `report.py` | Builds `reports/results.md` from the metrics files that exist. |

Design decisions:

- The test split is used once per model, after all choices are made. The baseline picks its hyperparameters by 5-fold cross-validation on the training split. 10kGNAD has no validation split, so the transformer holds out 10% of train (stratified) to choose the best epoch.
- Model selection uses macro F1, not accuracy. The classes are imbalanced (485 Kultur articles against 1,510 Panorama in train), and macro F1 counts every section equally.
- TF-IDF uses `sublinear_tf` so long articles do not dominate, `min_df=2` to drop one-off tokens, and `max_df=0.9` in place of a German stop-word list.
- The fine-tune is a hand-written loop and not `transformers.Trainer`. It is short, and truncation, warmup, checkpoint selection and the single test evaluation are all visible in one function.
- `torch` and `transformers` are imported inside `gnad.transformer.run`, so the rest of the package and the tests work without them.

## How to run

Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

python -m gnad.download     # 27 MB into data/raw/ (git-ignored)
python -m gnad.baseline     # about 4 minutes on a laptop: 30 CV fits plus the refit
python -m gnad.report       # writes reports/results.md
```

Classify a text with the trained baseline:

```bash
python -m gnad.predict "Der ÖFB-Teamchef nominiert seinen Kader für das Länderspiel gegen Ungarn."
```

Output of that command with the baseline from the run under [Results](#results):

```text
Sport          0.969
Web            0.012
Etat           0.005
```

No API key or account is needed for anything in this repository. The dataset and the pretrained model are public downloads.

## Tests

```bash
pytest -q
```

38 tests, a few seconds. They do not need the dataset, the network or torch. The baseline tests run on a small synthetic corpus built in `tests/conftest.py` (random draws from a hand-written vocabulary per section). That corpus only exercises the code paths; scores on it mean nothing about real news.

Covered: CSV parsing with semicolons, quotes, apostrophes and umlauts in the text; rejection of unknown labels, wrong field counts and empty texts; checksum verification; metrics against a hand-computed example; the baseline end to end (search, report, plot, saved model, reload); the fine-tune's validation split, step schedule, config validation and device choice; the results table.

Not covered: the transformer training loop itself, because it needs torch and the pretrained weights.

GitHub Actions runs the same command on Python 3.10 and 3.13 (`.github/workflows/tests.yml`).

## Results

Everything in this section comes from one run of `python -m gnad.baseline` followed by `python -m gnad.report` on the official 10kGNAD split (9,245 train, 1,028 test articles), with Python 3.13.9 and scikit-learn 1.10.0 on macOS. The full output is in `reports/baseline/metrics.json`.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Majority class (always Panorama) | 0.1634 | 0.0312 |
| TF-IDF + logistic regression | 0.8862 | 0.8911 |
| distilbert-base-german-cased | not run | not run |

The baseline classified 911 of 1,028 test articles correctly.

Cross-validation on the training split (mean macro F1 over 5 folds, standard deviation in brackets):

| n-grams | C = 1 | C = 10 | C = 100 |
|---|---|---|---|
| words | 0.826 (0.006) | 0.852 (0.008) | 0.852 (0.007) |
| words + bigrams | 0.791 (0.007) | 0.839 (0.004) | 0.846 (0.006) |

The search picked single words with C = 100, by a margin of 0.0001 over C = 10. That is far inside the fold-to-fold spread, so the two settings are equivalent in practice. Adding bigrams grew the vocabulary from 76,986 to 367,164 terms and did not help. The search took 242 seconds.

Per class on the test split:

| Section | Precision | Recall | F1 | Test articles |
|---|---|---|---|---|
| Etat | 0.945 | 0.776 | 0.852 | 67 |
| Inland | 0.865 | 0.882 | 0.874 | 102 |
| International | 0.878 | 0.854 | 0.866 | 151 |
| Kultur | 0.923 | 0.889 | 0.906 | 54 |
| Panorama | 0.817 | 0.851 | 0.834 | 168 |
| Sport | 0.992 | 0.975 | 0.983 | 120 |
| Web | 0.906 | 0.917 | 0.911 | 168 |
| Wirtschaft | 0.832 | 0.879 | 0.855 | 141 |
| Wissenschaft | 0.931 | 0.947 | 0.939 | 57 |

![Confusion matrix of the baseline on the test split](reports/baseline/confusion_matrix.png)

What the numbers show:

- Sport is nearly solved by word counts alone (F1 0.983).
- Panorama is the weakest section (F1 0.834). It is the paper's general news section, and it trades errors with International, Inland and Wirtschaft in both directions. The largest single confusion is 12 International articles predicted as Panorama.
- Etat (media news) has the lowest recall, 0.776. Its 15 misses are spread over five other sections, with Web taking 5.
- The terms with the highest weights are what a reader would expect: `spö`, `fpö`, `övp` for Inland; `orf`, `journalisten`, `chefredakteur` for Etat; `forscher`, `wissenschafter`, `universität` for Wissenschaft. All nine lists are in `metrics.json` under `top_terms`.

Two things in the data:

- One test article also appears word for word in the training split, and one training article appears twice. The official split was left untouched so the numbers stay comparable with other work on 10kGNAD. One article out of 1,028 moves accuracy by at most 0.001.
- The test macro F1 (0.891) is higher than the cross-validated one (0.852). The final model trains on all 9,245 articles and each CV fold trains on 80% of them, which explains part of the gap. The rest has not been investigated.

## Not run yet

- DistilBERT fine-tune (`python -m gnad.transformer`). Written, not executed. There are no transformer results anywhere in this repository, and `gnad.report` leaves the model out of `reports/results.md` until a `reports/transformer/metrics.json` exists. It needs:
  - `pip install -r requirements-train.txt` (torch and transformers, several GB installed).
  - A download of the pretrained weights from the Hugging Face hub on first use. No token is required for this model.
  - A GPU, or Apple silicon through MPS. The script picks CUDA, then MPS, then CPU. It will also run on CPU. That has not been timed; three epochs over about 8,300 articles at 256 tokens will be slow.

  Because the loop has never been executed, expect to fix something on the first run. The parts that could be tested without torch are tested: the validation split, the warmup schedule arithmetic, config validation, device choice, and the logits-to-metrics path it shares with the baseline.
- GitHub Actions workflow. The file is in the repository, but nothing has been pushed, so it has never run on GitHub.

## Limitations

- One newspaper, one country, articles from 2015 and 2016. The top terms include Austrian parties and the names of people in the news at the time. The model will probably do worse on German or Swiss outlets and on current articles; that has not been measured.
- The labels are the newspaper's sections, and sections overlap. A story about a bank's IT failure could sit in Web or Wirtschaft. Some of the "errors" are articles that could reasonably have been filed either way, which puts a ceiling on any model's score here.
- One training run with one seed. There are no confidence intervals on the test numbers. With 1,028 test articles, a difference of about one accuracy point between two models is within noise.
- The grid is small. C = 100 is the largest value tried, and the bigram model was still improving there.
- `predict_proba` output is not calibrated. Whether a reported 0.97 is right 97% of the time has not been checked.
- The transformer reads only the first 256 tokens of an article by default (512 is the model's hard limit). The median article has 298 words, which is more than 256 subword tokens, so most articles are truncated. The baseline sees the full text.
- `scikit-learn` is pinned below 1.14. Version 1.10 deprecates the `C` parameter of `LogisticRegression` in favour of `alpha = 1/C`, and prints a `FutureWarning` during training.

## Next steps

- Run the fine-tune and add its row to the results table, with training time and device, so the comparison includes cost.
- Repeat both models over several seeds and report the spread.
- Add character n-grams to the baseline. German compounds (`Flüchtlingsunterkunft`, `Bankenaufsicht`) share stems that word-level TF-IDF treats as unrelated tokens.
- For the transformer, try head-plus-tail truncation, since the first 256 tokens may not be the most informative ones.
- Read the misclassified Panorama and Etat articles and sort them into model errors and debatable labels.

## Licence

The code is under the MIT licence (see `LICENSE`).

The dataset is not included in this repository. 10kGNAD was compiled by Timo Block from the [One Million Posts Corpus](https://ofai.github.io/million-post-corpus/) (Schabus, Skowron and Trapp, SIGIR 2017). The 10kGNAD README gives the licence of the article texts as CC BY-NC-SA 4.0, which excludes commercial use. Check the terms before using the data or a model trained on it for anything beyond research.
