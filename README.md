# Visit_with_Us_MLOps

Wellness Tourism Package Prediction using MLOps.

An end-to-end MLOps pipeline that predicts whether a customer will purchase the
Wellness Tourism Package **before** the customer is contacted.

## Repository structure

```
Visit_with_Us_MLOps/
├── .github/workflows/pipeline.yml   # GitHub Actions workflow (CI/CD)
├── data/tourism.csv                 # registered dataset
├── src/
│   ├── validate_data.py             # data registration and validation
│   ├── prepare_data.py              # cleaning and train/test split
│   ├── train_model.py               # tuning, MLflow tracking, evaluation
│   └── smoke_test_app.py            # checks the app with the committed model
├── models/
│   ├── best_model.pkl               # committed automatically by the pipeline
│   └── metrics.json                 # test metrics of the committed model
├── app.py                           # Streamlit app
├── requirements.txt                 # deployment dependencies
└── requirements-train.txt           # pipeline dependencies
```

## Pipeline

The workflow in `.github/workflows/pipeline.yml` runs on every push to `main`
that changes the data, code or dependencies (and can be started manually):

1. **register-data** – validates `data/tourism.csv` (expected columns, summary).
2. **prepare-data** – cleans the data, removes unnecessary columns, creates the
   train/test split and uploads it as a workflow artifact.
3. **train-model** – downloads the artifact, tunes Random Forest and Gradient
   Boosting with GridSearchCV, logs every tuned parameter combination to MLflow,
   evaluates the best model and commits `models/best_model.pkl` to `main`.
4. **deploy** – smoke-tests the Streamlit app with the committed model.
   Streamlit Community Cloud redeploys the app automatically on the push.

## Run locally

```
pip install -r requirements-train.txt
python src/validate_data.py
python src/prepare_data.py
python src/train_model.py
streamlit run app.py
```
