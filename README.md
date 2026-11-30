# Claims Utilization Prediction Model

This project predicts, for each member, two things about the next 30 days:
- **Likelihood:** the probability the member uses any service.
- **Cost:** how much the plan is expected to pay.

You can train three model types: linear, random forest (`rf`) or XGBoost (`xgb`).

## Setup

You need Python 3.11. Run all commands from the project root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

- **macOS:** XGBoost also needs OpenMP. Install it with `brew install libomp`.
- **Data:** the dataset should be at `files/Sample Dataset v2/Claim Utilization_Sample Claims Dataset.xlsx`.

## Run the notebooks

| Notebook | What it covers |
|---|---|
| `exploration.ipynb` | EDA, data quality checks, and how the sample was generated |
| `modeling.ipynb` | Features, model comparison, model selection, business use cases |

Open them in Jupyter or VS Code and run all cells. To run one headless instead:

```bash
pip install nbconvert   # only needed for this command
jupyter nbconvert --to notebook --execute --inplace modeling.ipynb
```

Running `modeling.ipynb` writes trained models to `models/` and member scores to `outputs/`.

## Train and predict from the command line

```bash
# Train. --model is linear, rf or xgb; --target is likelihood or cost.
python -m src.predictor train --model xgb --target likelihood --out models/xgb_likelihood.joblib

# Score every member as of a date
python -m src.predictor score --bundle models/xgb_likelihood.joblib --as-of 2026-06-01 --out outputs/scores.csv

# Predict for one member from features you supply
python -m src.predictor predict --bundle models/xgb_likelihood.joblib \
    --features '{"MemberAge": 45, "hist_visits": 2, "days_since_last_visit": 12}'
```

## Train and predict in Python

```python
from src.predictor import train, predict, score_members

model = train(model_type="rf", target="cost")
predict(model, {"MemberAge": 30, "ever_contacts": 1})
score_members(model, as_of="2026-06-01")
```

Any feature you don't supply is filled with its median from the training data. To see the full list of feature names, run `from src.predictor import FEATURES`.

## Project layout

```
claims_model/   data cleaning, feature building, model and plotting helpers
src/            predictor.py: train, predict and score (Python or command line)
models/         saved models
outputs/        member scores, model comparison
files/          assessment brief and raw data
```
