# How to Run the Genetic Disorder Predictor

This assumes the folder layout from your screenshot:

```
project-root/
├── .model-venv/          (venv will live here)
├── data/
│   ├── sample_submission.csv
│   ├── test.csv
│   └── train.csv
├── outputs/
│   ├── model_features.npy
│   └── model.json
├── src/
│   ├── model.py
│   ├── predict.py
│   └── preprocess.py
├── main.py
└── requirements.txt
```

## 1. Create the virtual environment

From `project-root`:

```bash
python3 -m venv .model-venv
```

Naming it `.model-venv` (not just `.venv`) matches what's already in your tree — some editors auto-detect `.venv`, so keep that in mind if you rename it later.

## 2. Activate it

**macOS / Linux:**
```bash
source .model-venv/bin/activate
```

**Windows (PowerShell):**
```powershell
.model-venv\Scripts\Activate.ps1
```

**Windows (cmd.exe):**
```cmd
.model-venv\Scripts\activate.bat
```

You'll know it's active when your prompt is prefixed with `(.model-venv)`.

## 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Your `requirements.txt` pins fairly recent releases (numpy 2.4, pandas 3.0, xgboost 3.3, shap 0.52). If any wheel fails to build on your platform, it's usually because pip is falling back to source builds — upgrading pip first (step above) generally fixes it.

## 4. Make `src/` a package

`main.py` imports with `from src.preprocess import ...`, which means `src/` needs an `__init__.py` (even an empty one) so Python treats it as a package:

```bash
touch src/__init__.py
```

If you already have this and it's just not shown in the screenshot, skip this step.

## 5. Run it

Always run from `project-root` (not from inside `src/`), since the paths in `main.py` are relative to it:

```bash
python main.py
```

What happens on a run:
1. Loads and preprocesses `data/train.csv`
2. Trains `GeneticDisorderClassifier` (SMOTE + XGBoost, with early stopping — expect this to take a bit given `n_estimators=2000`)
3. Evaluates on the held-out real test split and prints a classification report + confusion matrix
4. Saves the model to `outputs/model.json` and `outputs/model_features.npy`
5. Prints the top 15 feature importances

The interactive prediction menu (`predict_from_input` / `predict_from_csv`) is currently commented out in `main.py`, so it won't prompt you — it'll just train, evaluate, save, and print importances. Uncomment that block if you want the manual/CSV prediction flow at the end of the run.

## 6. Deactivate when done

```bash
deactivate
```

## Notes:

- **`clf.save(MODEL_PATH)`** calls `os.makedirs(os.path.dirname(path), exist_ok=True)`, so `outputs/` will be created automatically if missing — you don't need to pre-create it.
- **Re-running `main.py`** overwrites `outputs/model.json` and `outputs/model_features.npy` each time, since it always retrains from scratch. If you want to just load the existing model and predict without retraining, you'd write a small script that does `clf = GeneticDisorderClassifier(); clf.load("outputs/model.json")` instead of calling `main.py`.
- **SHAP + XGBoost version pairing**: shap 0.52 with xgboost 3.3 is a fairly new combo — if `clf.explain()` throws a shape error later, it's usually the `list` vs `2D array` branching in `explain()` needing a tweak for whatever SHAP output format that specific xgboost version returns.