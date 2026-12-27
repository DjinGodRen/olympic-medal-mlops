# Olympic Medal Outcome Predictor

An end-to-end MLOps application that predicts whether an Olympic athlete-event entry is likely to win a medal. The project uses the Kaggle **120 Years of Olympic History: Athletes and Results** dataset and combines a tabular scikit-learn classifier with a Nebius AI Studio-compatible LLM interface.

This tool is intended for coaches, sports analysts, students, and portfolio reviewers. It supports historical exploratory questions; it is not a guarantee of athletic performance.

## Dataset

- Source: Kaggle, `heesoo37/120-years-of-olympic-history-athletes-and-results`
- Task: binary classification
- Target: `MedalBinary` (`1` if Gold, Silver, or Bronze; `0` otherwise)
- Minimum relevant features: athlete sex, age, height, weight, NOC-derived region, Olympic year, season, host city, sport, and event
- The raw CSV is excluded from Git and should be tracked with DVC.

## Setup

Use Python 3.11.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
copy .env.example .env
```

Create a Kaggle API token at Kaggle and place `kaggle.json` in `$env:USERPROFILE\.kaggle\`. Download the data:

```powershell
python src/download_data.py
```

If the CLI is not configured, download `athlete_events.csv` manually from Kaggle and place it at `data/raw/athlete_events.csv`.

Configure the LLM key locally:

```text
NEBIUS_API_KEY=your-key
NEBIUS_BASE_URL=https://api.tokenfactory.nebius.com/v1
NEBIUS_MODEL=meta-llama/Llama-3.3-70B-Instruct
```

For LLM-free testing, leave `NEBIUS_API_KEY` unset. The interface will use a deterministic parser and response fallback.
If an existing `.env` or deployment environment sets `NEBIUS_BASE_URL`, update it separately; it overrides the application default. See the [Nebius quickstart](https://docs.tokenfactory.nebius.com/quickstart) for the current endpoint.

### Separately fine-tuned local language model

The project also supports a separately fine-tuned **Qwen2.5-0.5B-Instruct** model using a LoRA adapter on an Intel XPU. It is an adaptation of an existing open model, not an LLM trained from scratch. The adapter is trained to extract athlete features from synthetic questions generated locally from the training split; it does not train the medal classifier or improve the classifier's F1. Local-mode explanations are deterministic templates, not responses fine-tuned for explanation.

On this machine, training used the Intel Arc 140V GPU, 384 synthetic training examples, and 96 optimizer steps. The examples include complete and incomplete athlete descriptions. The trained adapter is included in Git; the public base model is downloaded separately. The model is evaluated separately on synthetic examples derived from the validation split; see `reports/llm_extraction_metrics.json` after running the evaluation. A tiny templated evaluation does not establish reliability on conversational queries, missing values, or unseen formats. An earlier adapter invented details for an incomplete question. In local mode, the application therefore requires you to review and confirm the extracted fields before it calls the medal classifier.

The revised adapter extracted all fields correctly on 16 of 16 held-out **templated** examples. This is a narrow smoke test, not a measure of real-world accuracy. In a separate conversational check, it identified the athlete's age but failed to extract the stated sport and country, so it asked for them again. Expect omissions or invented details, and correct the review form. The full recorded metrics are summarized below.

Using Python 3.11 on Windows, set up and train the adapter locally:

```powershell
py -3.11 -m venv .venv-llm
.\.venv-llm\Scripts\python.exe -m pip install -r requirements.txt -r requirements-llm.txt
.\.venv-llm\Scripts\python.exe src\train_llm.py
.\.venv-llm\Scripts\python.exe src\evaluate_llm.py
```

Training requires the processed CSV splits (`python src/preprocess.py`) and an Intel GPU available through `torch.xpu`. The first run downloads the public base model; training examples remain local. The adapter is saved under `models/olympic_llm_adapter`.

To select local parsing in the Streamlit application, set these values in `.env`, using the actual project path:

```text
OLYMPIC_LLM_BACKEND=local
OLYMPIC_LLM_PYTHON=C:\path\to\olympic-medal-mlops\.venv-llm\Scripts\python.exe
```

Then start Streamlit using the application's environment (`streamlit run src/app.py`). It invokes the local language model using the separate Python environment. After extraction, correct the displayed JSON and click **Confirm details and predict**; no local-mode prediction runs before confirmation. Local inference needs the adapter and the base model and can take over a minute per request on this machine. The saved medal classifier was trained with scikit-learn 1.9.1, so that version is pinned for compatible loading. Only load model files from trusted sources.

### GitHub Codespaces (CPU)

The classifier, history lookup, and fine-tuned adapter are provided through Git and Git LFS. In an existing Codespace, pull the latest commit and LFS files, then use Python 3.11:

```bash
git pull
git lfs install --local
git lfs pull
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-llm-cpu.txt
export OLYMPIC_LLM_BACKEND=local
export OLYMPIC_LLM_PYTHON="$(command -v python)"
streamlit run src/app.py
```

The first request downloads the Qwen base model. Inference uses the CPU when an Intel XPU is unavailable, can consume substantial memory and CPU, and may take several minutes; it starts a new model process for each request. The extracted fields still require review. The CPU settings are for inference only; training still requires Intel XPU. LFS storage and downloads count toward the repository owner's GitHub quota.

## DVC

The CSVs are DVC-tracked by pointer files, but no shared remote is configured, so `dvc pull` cannot retrieve them from this repository. Use the Kaggle download above, or configure an accessible shared remote and push both files:

```powershell
dvc remote add -d storage \\shared-server\olympic-dvc-storage
dvc push
git add .dvc/config data/raw/athlete_events.csv.dvc data/raw/noc_regions.csv.dvc
```

The example requires a shared location accessible to everyone who needs the data. Commit the `.dvc` pointers and remote configuration, never the raw CSV or credentials.

## Run the pipeline

```powershell
python src/preprocess.py
python src/run_experiments.py
python src/compare_experiments.py
python src/evaluate.py
pytest tests/ -v
streamlit run src/app.py
```

Training reads split settings and paths from `configs/config.yaml`. MLflow runs are stored locally in `mlruns/`. Inspect them with:

```powershell
mlflow ui --backend-store-uri ./mlruns
```

## Docker

```powershell
docker build -t olympic-medal-mlops .
docker run --rm -p 8501:8501 --env-file .env olympic-medal-mlops
```

Open `http://localhost:8501`.

## Architecture

```mermaid
flowchart LR
    A["Kaggle athlete-events CSV"] --> B["Validation and cleaning"]
    B --> C["Chronological train / validation / test splits"]
    C --> D["Three algorithm configurations"]
    D --> E["MLflow experiment tracking"]
    E --> F["Best pipeline model"]
    G["Natural-language user query"] --> H["Nebius-compatible LLM parser"]
    H --> I["Validated structured features"]
    I --> F
    F --> J["Prediction probability"]
    J --> K["LLM explanation"]
```

Preprocessing joins `noc_regions.csv` to map Olympic NOC codes to named regions. It adds the athlete's prior medals and prior Games participation, plus historical event and region-event medal rates. Each is computed strictly from earlier Games, excluding every result from the prediction's Games; athlete IDs and names are not model features. The app derives event rates from the saved history lookup and asks for the athlete's prior record. It imputes missing numeric values by median and missing categories by most-frequent training values, then scales numerics and one-hot encodes categories. All learned preprocessing is fitted through a scikit-learn pipeline.

## Model results

Splits are chronological: train through 2008, validate on 2010-2012 Games, and evaluate on the 2014-2016 Games. The following validation metrics and decision thresholds were recorded for all five configurations (rounded to three decimals):

| Configuration | Threshold | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.651 | 0.812 | 0.390 | 0.572 | 0.463 | 0.793 |
| Random Forest, 100 trees | 0.544 | 0.828 | 0.424 | 0.581 | 0.490 | 0.810 |
| **Random Forest, 250 trees** | **0.586** | **0.846** | **0.462** | **0.527** | **0.493** | **0.811** |
| Gradient boosting, 100 estimators | 0.252 | 0.837 | 0.440 | 0.535 | 0.483 | 0.805 |
| Gradient boosting, 250 estimators | 0.247 | 0.836 | 0.438 | 0.544 | 0.485 | 0.809 |

The 250-tree Random Forest was selected by validation F1. Its future-Games test metrics are:

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.848 |
| Precision | 0.467 |
| Recall | 0.500 |
| F1 | 0.483 |
| AUC | 0.819 |

The decision threshold was chosen on the 2010-2012 validation period only; it was not tuned on the 2014-2016 test set. Past-only athlete and event-history features were added, and athlete identity is excluded to reduce memorization. However, an earlier version of the 2014-2016 test results was inspected before further feature changes, so this is not a fully untouched final holdout. A new independent evaluation is needed for an unbiased final claim.

Earlier random-split experiments recorded test F1 of approximately 0.529 at the default threshold and 0.579 after validation threshold selection; these are not directly comparable to the chronological results. The comparison report contains full-precision values for the five validation runs. MLflow records additional local experiment runs alongside DVC input hashes, split protocol, and feature-set version. Further gains likely require additional pre-event information not in this dataset, such as qualifying marks, world rankings, and recent competition results.

### Local LLM metrics

The fine-tuned adapter's recorded evaluation used 16 held-out synthetic templated examples, not a conversational benchmark:

| Metric | Result |
| --- | ---: |
| Valid JSON fraction | 1.000 (16/16) |
| Exact-record accuracy | 1.000 (16/16) |
| Field accuracy | 1.000 |

Training recorded a first loss of 0.196403 and a final loss of 0.000277 over 96 optimizer steps. Training loss does not establish generalization, and the conversational omission described above illustrates this limitation.

## LLM usage and edge cases

The user supplies an athlete description in plain English, including prior Olympic medal count and prior Games participation. Nebius AI Studio receives the text and returns structured athlete fields. The app derives event and region-event rates from the saved history lookup, then the trained model returns medal/no-medal probability. The LLM then explains the result and limitations.

Missing fields produce a clarification request. Out-of-scope questions, such employment or medical questions, are rejected. Ambiguous or invalid numeric values should be corrected by clarifying questions rather than sent as predictions. Events must use a dataset label and match their sport. For years in the dataset, season and city must match a recorded Games; years outside the dataset are not checked against a host catalog. Prior medals require at least one prior Games. These checks do not establish that an event was held at a particular Games.

### User-suggested improvements

- **Everyday measurements:** The parser recognizes common shorthand such as `6'2"` and `175 lbs`, converting it to centimetres and kilograms. Conflicting measurements need clarification.
- **Athlete location:** A US hometown can be interpreted as `USA`, but a hometown or state does not establish which country an athlete represents. Confirm the region; the required city is the Olympic host city, not the athlete's hometown.
- **Olympic and national history:** An explicit statement that an athlete has never participated in the Olympics can be interpreted as zero prior Olympic Games and medals. National meets and medals are not counted as Olympic history.
- **Event guidance:** Open **Required details and event examples** in the app for descriptions of the required inputs and a selectable fictional question for each historical event in the dataset. The parser can recognize a `100 meter dash` as an Athletics event when the recorded sex is supplied. Historical examples use an actual Games and host city, but the event might not be contested today.
- **Race times and national results:** These details are not currently model inputs. Supporting them in predictions would require trustworthy pre-event data, retraining, and a new evaluation; merely mentioning them does not affect the score.

The tracked `data/event_examples.csv` and `data/games_catalog.csv` catalogs are rebuilt from the raw dataset by preprocessing. Review extracted fields before predicting; the local language model can still misread details. Olympic year, season, and host city must be supplied when missing.

## Testing

```powershell
pytest tests/ -v
```

The suite covers preprocessing, model behavior, interface parsing, and consistency validation:

1. Cleaning missing values and creating the binary target.
2. Preprocessing, encoding, scaling, and input immutability.
3. Historical features using only prior Games.
4. Chronological training, validation, and test splits.
5. Random Forest prediction shape and fixture performance.
6. Decision threshold selection on validation labels.
7. Natural-language parsing and invalid or out-of-scope inputs.
8. Historical lookup, local extraction, and the confirmation requirement.
9. Games, sport-event, and prior-medal consistency checks for both prediction paths.

The tests do not load the published model files or make LLM API calls.

## Repository structure

- `src/preprocess.py`: cleaning and held-out splitting
- `src/train.py`: pipeline training and MLflow logging
- `src/run_experiments.py`: five experiment configurations
- `src/compare_experiments.py`: `mlflow.search_runs()` comparison
- `src/evaluate.py`: held-out metrics
- `src/interface.py`: LLM parsing and model invocation
- `src/app.py`: Streamlit interface
- `tests/`: preprocessing, model, and interface tests
- `configs/config.yaml`: all runtime and training settings

## Demo

Record a short screen capture showing:

1. A complete athlete query.
2. Parsed fields and model probability.
3. A missing-field edge case.
4. An out-of-scope edge case.

## Reflection

The main technical challenge is predicting a rare outcome from athlete and event attributes without using identity or future results. A future-Games evaluation yields lower F1 than a random split. Further improvements should add genuine pre-event performance data, use multiple rolling Games-based holdouts, and report subgroup and calibration diagnostics before claiming higher performance.
