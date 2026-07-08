# Genetic Disorder Prediction Model

A machine learning tool that predicts the likely category of genetic disorder — mitochondrial, multifactorial, or single-gene inheritance — from patient clinical and family history data, with SHAP-based explanations for each prediction.

Built as a research project using the ["Of Genomes and Genetics"](https://www.kaggle.com/datasets/aibuzz/predict-the-genetic-disorders-datasetof-genomes-and-genetics) dataset.

## What it does

Given a patient record (family genetic history, prenatal factors, symptoms, lab test results, etc.), the model predicts which of three broad genetic disorder categories the patient falls into, and explains *why* — surfacing the specific clinical indicators that pushed the prediction toward or away from that diagnosis.

## How it works

- **Preprocessing** (`src/preprocess.py`) — cleans raw patient records, imputes missing values (median for numeric, mode for categorical), and encodes binary/categorical fields into a fully numeric feature matrix.
- **Model** (`src/model.py`) — an XGBoost multi-class classifier (`GeneticDisorderClassifier`). Class imbalance in the three disorder categories is corrected with SMOTE, applied only to the training split so evaluation always happens on real, unmodified patient data.
- **Explainability** (`src/predict.py`) — uses SHAP's `TreeExplainer` to identify which features most influenced each individual prediction, then translates the raw feature names and SHAP values into a plain-language clinical explanation.
- **Entry point** (`main.py`) — wires the pipeline together: load → clean → train → evaluate → save.

## Tech stack

- Python
- XGBoost
- scikit-learn
- imbalanced-learn (SMOTE)
- SHAP
- pandas / NumPy

## Project structure

```
project-root/
├── data/               # train/test CSVs
├── outputs/            # saved model + feature list
├── src/
│   ├── preprocess.py   # cleaning, imputation, encoding
│   ├── model.py         # GeneticDisorderClassifier (train/evaluate/save/load/predict/explain)
│   └── predict.py       # CSV/manual prediction + explanation formatting
├── main.py              # pipeline entry point
└── requirements.txt
```

## Setup & usage

See [`how-to-run.md`](./how-to-run.md) for full venv setup and run instructions.

Quick version:

```bash
python3 -m venv .model-venv
source .model-venv/bin/activate    # or .model-venv\Scripts\activate on Windows
pip install -r requirements.txt
python main.py
```

## Status

Actively in development. Core training/evaluation pipeline is complete; the interactive prediction and explanation flow (`predict_from_input` / `predict_from_csv`) is implemented and ready to be wired back into `main.py`.

## Disclaimer

This is a research/educational tool, not a diagnostic device. Predictions and explanations are not a substitute for professional medical evaluation.

## Author

Umbra Ortiz ([@Umbee](https://github.com/LightInUmbra))