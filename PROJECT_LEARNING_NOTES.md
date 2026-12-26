# Olympic medal project: conversation and decision notes

This is a learning-oriented recap of our conversation and the work done, not a verbatim transcript. Results describe the work completed in this session; future runs may differ.

## 1. The request

The capstone called for a trained ML model and an LLM-powered natural-language interface, supported by preprocessing, experiment tracking, tests, and documentation. You chose the Olympic athletes and results dataset and asked for a separate project that leaves the employee-attrition repository untouched.

**Correction:** I initially said this chat was restricted to read-only work. That was incorrect. We subsequently created and edited the separate Olympic project.

## 2. Dataset and prediction task

You supplied `athlete_events.csv` and `noc_regions.csv`. The athlete file contains 271,116 records: an athlete can appear in multiple events and Games. The task is binary classification:

- **1:** the athlete-event record received a gold, silver, or bronze medal.
- **0:** the record did not receive a medal.

The configured preparation keeps a reproducible sample of up to 120,000 records from 1960 onward. The NOC lookup supplies region names.

**Why this matters:** one row is an athlete's entry in an event, not necessarily a unique athlete. Repeated entries, team events, and different eras can make a random row split look more optimistic than performance on future Games.

## 3. Project organization and reproducibility

We initialized a separate Git repository and added DVC pointers for the source CSVs. The raw data and most generated models are excluded from Git; the selected classifier, history lookup, and fine-tuned language adapter are published using Git and Git LFS. A YAML configuration holds paths, split boundaries, and experiment settings. MLflow records experiments, including metrics and model artifacts.

**Why:** Git keeps code and small metadata manageable; DVC pointers identify larger datasets; MLflow makes model comparisons inspectable. A pointer alone does not share the data: a fresh clone also needs the CSVs or access to a configured DVC remote.

We published the project on GitHub. The classifier is larger than GitHub's regular per-file limit, so its file, the history lookup, and larger adapter files use Git LFS. A fresh Codespace needs the LFS files; the public Qwen base model is downloaded separately. Git LFS storage and downloads count toward the owner's quota.

Important project files:

- [Configuration](configs/config.yaml)
- [Data preparation](src/preprocess.py)
- [Training](src/train.py) and [experiment sweep](src/run_experiments.py)
- [Experiment comparison](src/compare_experiments.py)
- [Evaluation](src/evaluate.py)
- [Natural-language interface](src/interface.py) and [Streamlit app](src/app.py)

## 4. Preprocessing choices

The model pipeline imputes missing numeric values with training-set medians, scales numeric columns, and encodes categories. Unseen categories are allowed by the encoder. Preprocessing is fitted on training data rather than the test set.

**Why:** using test-set statistics when fitting an imputer or scaler would leak information from evaluation into training. A pipeline ties preprocessing to the trained estimator so inference uses the same transformations.

The model excludes athlete IDs and names. We added past-performance features:

1. Number of medals in previous Olympic Games.
2. Number of previous Games participated in.
3. Historical medal rate for the event.
4. Historical medal rate for the region in that event.

These features are calculated from Games before the prediction year. Current-Games results must not be used. The application asks for the athlete's previous record and uses a saved lookup for event history.

**Tradeoff:** historical medal results can be useful signals, but the dataset does not include stronger pre-event measures such as current world ranking, qualifying time, or recent injuries. A new athlete or event also has little or no history.

## 5. From a random split to a chronological evaluation

Initially, we used a stratified random row split. The best Random Forest achieved about **0.529 F1** on that split's test set. Selecting a decision threshold on its validation split produced about **0.579 F1** on that same random-split test set.

To make evaluation closer to the intended question—predicting a later Games—we changed the split:

| Purpose | Games years | Rows |
| --- | --- | ---: |
| Training | Through 2008 | 99,393 |
| Validation | 2010 and 2012 | 9,873 |
| Future-period test | 2014 and 2016 | 10,734 |

The validation split chooses both the model and the probability threshold used for a medal classification. The future-period test is not used to optimize the threshold.

**Why:** random splits can mix records from the same era and athlete across splits; later-Games evaluation better tests performance under time shift. It is still only one historical holdout and cannot guarantee performance on future Olympics.

**Important limitation:** during development, we inspected an earlier version of the 2014–2016 test results before adding further features and evaluating again. Therefore, the final test is a future-period holdout, but it is **not a fully untouched, independent final test of the entire development process**. A new, later holdout or an additional independently reserved dataset is needed for an unbiased final claim after these iterations.

## 6. Five model experiments

We compared logistic regression, two Random Forest sizes, and two gradient-boosting sizes. The following are the recorded **validation** F1 scores after adding event-history features:

| Configuration | Validation F1 |
| --- | ---: |
| Logistic regression | 0.463 |
| Random Forest, 100 trees | 0.490 |
| Random Forest, 250 trees | **0.493** |
| Gradient boosting, 100 estimators | 0.483 |
| Gradient boosting, 250 estimators | 0.485 |

The 250-tree Random Forest was selected because it had the highest validation F1 among these configurations. Its selected threshold was approximately **0.586**, rather than automatically using 0.5. The difference between the two forest validation scores is small; it should not be treated as proof that the larger forest will always be better.

**Why F1:** medals are relatively rare. Accuracy alone can look high even when a model misses many medalists. F1 combines precision and recall: precision measures how many predicted medalists actually medaled, while recall measures how many actual medalists were identified.

## 7. Measured outcome

The selected model's recorded 2014–2016 test results:

| Metric | Value |
| --- | ---: |
| Accuracy | 0.848 |
| Precision | 0.467 |
| Recall | 0.500 |
| F1 | **0.483** |
| ROC AUC | 0.819 |

We did not use the test set to pick a threshold. As noted above, the test period was consulted during iterative development, so the final figure needs confirmation on new data.

**Interpretation:** precision of 0.467 means fewer than half of the model's positive predictions were actual medal-winning records in this evaluation. Recall of 0.500 means it identified about half of the medal-winning records. AUC measures ranking across thresholds; it is not the same as F1 at the chosen threshold.

The forest uses class weighting, and its displayed probability has not been demonstrated to be calibrated. Treat it as a model score, not a verified real-world chance.

## 8. The language model and app

The flow is: user description → feature extraction → validation and historical lookup → trained classifier → result. The app supports a Nebius-compatible API, a deterministic fallback, and a separately fine-tuned local language model.

**Why separate the models:** the language model extracts athlete details; the Random Forest makes the medal prediction. The LLM does not improve the classifier's measured F1. Local-mode explanations are deterministic templates, not LLM-generated explanations.

You asked for a separately trained LLM. We adapted the existing **Qwen2.5-0.5B-Instruct** model using a LoRA adapter on an Intel Arc GPU; this is fine-tuning, not training a language model from scratch. Training used 384 synthetic examples and 96 optimizer steps. The revised adapter extracted all fields correctly on a small held-out templated set, but a conversational check missed stated details. This narrow evaluation does not establish real-world reliability.

An earlier adapter invented details for an incomplete question. To reduce that risk, local mode now shows an editable JSON review form and requires confirmation before the classifier runs. The fine-tuned model can still make mistakes, so the review is important. A live Nebius call was not verified by the earlier fallback smoke test.

**Your usability suggestions:** a question using feet-and-inches, pounds, a hometown, a sprint, and national competition results exposed missing-field errors. We added recognition for common height and weight shorthand, a way to interpret an explicit Olympic debut, and limited recognition of a 100-meter dash. A US hometown may be interpreted as `USA`, but this is not proof of the country represented. The required city is the Olympic host city, not the athlete's hometown; year and season must also be supplied. National medals do not count as Olympic medals, and race times and national results are not inputs to the classifier.

We also added an in-app guide describing each required field and selectable fictional examples for the dataset's historical event labels. The examples use historical Games and host cities; some events are no longer contested. The fallback parser was checked against every example, and representative examples were checked with the fine-tuned model. That does not guarantee every language-model extraction will be correct.

**Codespace tradeoff:** inference can run on a CPU when Intel XPU is unavailable, but it may be slow and use substantial memory. The project uses Python 3.11; some pinned dependencies lack Python 3.14 wheels. The [README](README.md) contains setup and run instructions.

## 9. Balancing test requirements and runtime

You asked to reduce the suite to five tests and document the choices. Related assertions were consolidated:

1. Natural-language parsing, incomplete and out-of-scope requests, and history lookup.
2. Random Forest prediction shape and fixture performance, plus threshold selection.
3. Missing-value handling, encoding, scaling, target creation, and input immutability.
4. Prior-Games-only athlete and event history.
5. Chronological training/validation/test ordering.

The reduced suite passed locally: **5 tests passed**. The previously observed run was about 2.8 seconds in the available environment; GitHub startup and dependency installation can take longer.

**Tradeoff:** combining assertions into fewer tests reduces the test count but not necessarily startup time, and a failure can hide later assertions in the same test. The original capstone rubric separately requests at least four preprocessing tests, two model tests, and two interface tests. We therefore split the retained checks into **eight tests**: the minimum satisfying those stated counts. The tests use small fixtures rather than loading the full dataset or published models. See the README for their current coverage.

## 10. What to learn from the process

- **Define the prediction unit.** Athlete-event rows are not independent athletes.
- **Split for the real use case.** Future-Games validation is harder, but more relevant than a random row split for forecasting.
- **Prevent leakage at feature time.** Historical rates must exclude the current and future Games.
- **Choose decisions on validation data.** Model configuration and classification threshold should not be chosen using the final test set.
- **Be honest about reused test data.** If the test period influenced subsequent design, reserve a new independent holdout before making a final performance claim.
- **Report metrics honestly.** Measured results do not guarantee future performance.
- **Distinguish model scores from calibrated probabilities.** Calibration requires separate evaluation.
- **Treat tests as checks, not proof.** A small synthetic fixture can catch regressions but does not establish real-world model quality.

## 11. Suggested next steps

1. Obtain trustworthy pre-event performance data with dates and source documentation.
2. Design rolling, chronological validation across several Games, keeping a new final period or dataset unseen until selection is complete.
3. Compare models on F1, precision, recall, calibration, and relevant sport or region subgroups.
4. Validate the LLM interface with real provider responses and difficult inputs; do not send secrets to the repository.
5. Configure a shareable DVC remote, verify a fresh clone with data, and create the demo required by the capstone.
6. Review the complete assignment rubric for requirements beyond the test counts.

For project-specific commands and the current configuration, see [README.md](README.md).
