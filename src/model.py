"""
model.py - By Umbra Ortiz [aka, @Umbee]

GenticDisorderClassifier - Core Model Class
Wraps XGBoost to predict one of three genetic disorder types from
a fully preprocessed patient record.

Imports ---- Purpose

- xgboost - the model itself
- sklearn - train/test splitting and evaluating metrics
- imblearn - SMOTE for handling class imbalance
- numpy - used for array operations
- os - for building file paths when saving/loading the model
- SHAP - Explainability of results
- Pandas - data analysis/manipulation
"""
import os
import shap
import numpy as np
import xgboost as xgb
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE

class GeneticDisorderClassifier:
    
    """
    Wraps an XGBoost multi-class classifier for genetic disorder prediction.
    
    Usage:
        clf = GeneticDisorderClassifier()
        clf.train(X, y)
        clf.evaluate(X_test, y_test, label_encoder)
        clf.save("outputs/model.json")
        prediction = clf.predict(patient_row)
    """
    
    def __init__(self):
        
        self.model = xgb.XGBClassifier(
            objective="multi:softprob",  # probabilities instead of hard classes
            num_class=3,
            
            n_estimators=2000,           # push further — early stopping will catch it
            learning_rate=0.005,         # slower learning = more careful refinement
            
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.7,        # use 70% of features per tree
            colsample_bylevel=0.7,       # add another layer of feature randomness
            
            reg_alpha=0.3,               # stronger L1 regularization
            reg_lambda=2.0,              # stronger L2 regularization
            min_child_weight=3,
            gamma=0.1,                   # minimum loss reduction to make a split
            
            eval_metric="mlogloss",
            early_stopping_rounds=75,    # more patience
            random_state=42,
            n_jobs=-1,
        )
        
        # Will store the feature column names after training
        # Needed later so single predictions use columns in the right order
        self.feature_names = None
        
        self.X_test = None  # held out before SMOTE for honest evaluation
        self.y_test = None
        
    """
    train()
    Trains the XGBoost model on the preprocessed dataset.
    Applies SMOTE first to balance the three disorder classes,
    then splits into train/validation sets and fits the model.

    Input: X (feature DataFrame), y (encoded target Series)
    Output: None
    """
    def train(self, X, y):
        
        # Store feature names now so predict() can align columns later
        # If the user submits a csv or text with rows and columns in the wrong order,
        # we can reorder it to match what the model was trained on
        self.feature_names = X.columns.tolist()
        
        # First hold out a real test set BEFORE any oversampling
        # This ensures evaluation is always on genuine patient data,
        # never on SMOTE-generated synthetic samples
        X_real_train, self.X_test, y_real_train, self.y_test = train_test_split(
            X, y,
            test_size=0.15,
            stratify=y,
            random_state=42,
        )
        
        # SMOTE (Synthetic Minority Oversampling Technique)
        # Now apply SMOTE only to the training portion
        # SMOTE balances all three classes to match the majority class count
        print("Applying SMOTE to balance classes...")
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X_real_train, y_real_train)
        
        print(f"After SMOTE distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        # Split resampled training data into train/validation
        # stratify=y ensures all three classes are represented in both splits
        # The validation set is used for early stopping — XGBoost will stop
        # training early if the validation score stops improving
        print("Splitting into train/validation sets...")
        X_train, X_val, y_train, y_val = train_test_split(
            X_resampled, y_resampled,
            test_size=0.15,
            stratify=y_resampled,
            random_state=42,
        )
        
        # Fit the model — eval_set lets XGBoost monitor validation performance
        # each round so early_stopping_rounds can kick in if need be
        print("Training XGBoost classifier...")
        self.model.fit(
            
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=50 # Prints progress every 50 rounds
            
        )
        
        print("Training complete!")
        
    """
    predict()
    Takes a single patient record and returns the predicted
    disorder class as a human-readable string.

    Input: patient_row (dict or single-row DataFrame),
        target_le (LabelEncoder from preprocess.py encode_features())
    Output: predicted class name as a string
    """
    def predict(self, patient_row, target_le):
        
        # If input is a plain directory, convert it to a single-row DataFrame
        # Lets users pass in either format
        if isinstance(patient_row, dict):
            patient_row = pd.DataFrame([patient_row])
            
        # Reorder columns to match training order
        # If there's a missing column from the input, fill it with 0
        # It prevents errors when user input is incomplete
        for column in self.feature_names:
            if column not in patient_row.columns:
                patient_row[column] = 0
        patient_row = patient_row[self.feature_names]
        
        # softprob returns a probability array per class
        # argmax picks the class with the highest probability
        proba = self.model.predict_proba(patient_row)[0]
        predicted_int = int(np.argmax(proba))
        predicted_label = target_le.inverse_transform([predicted_int])[0]
        
        return predicted_label
    
    """
    explain()
    Uses SHAP to explain why the model made a specific prediction.
    Returns the top Nth features that most influenced the decision,
    along with their direction (pushed toward or away from the result).

    Input: patient_row (dict or single-row DataFrame),
        top_n (how many features to show, default 5)
    Output: list of (feature_name, shap_value) tuples sorted by impact
    """
    def explain(self, patient_row, top_n=5):
    
        # Same input handling as predict()
        if isinstance(patient_row, dict):
            patient_row = pd.DataFrame([patient_row])
        
        for col in self.feature_names:
            if col not in patient_row.columns:
                patient_row[col] = 0
        patient_row = patient_row[self.feature_names]
        
        # TreeExplainer is the SHAP explainer built specifically for
        # tree-based models like XGBoost — much faster than the generic explainer
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(patient_row)
        
        # Get predicted class from probabilities
        proba = self.model.predict_proba(patient_row)[0]
        predicted_int = int(np.argmax(proba))
        
        # Handle different SHAP output shapes across versions
        if isinstance(shap_values, list):
            # List of arrays — one per class, take the predicted class
            class_shap_values = np.array(shap_values[predicted_int]).flatten()
        else:
            # Single 2D array — rows x features, take first row
            class_shap_values = np.array(shap_values[0]).flatten()
        
        # Pair each feature name with its SHAP scalar value
        # float() ensures each shap value is a plain number, not an array
        feature_impacts = [(feat, float(val)) for feat, val in zip(self.feature_names, class_shap_values)]
        feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
        
        return feature_impacts[:top_n]


    
    """
    evaluate()
    Runs the trained model against a test set and prints a full
    classification report showing precision, recall, and F1 score
    for each of the three disorder classes.

    Input: X_test (feature DataFrame), y_test (encoded target Series),
        target_le (LabelEncoder so we can print class names)
    Output: None - prints results to console
    """
    def evaluate(self, X_test, y_test, target_le):
        
        # Generate predictions on the test set
        y_pred = self.model.predict(X_test)
        
        # classification_report shows per-class metrics:
        # Precision = of all rows predicted as class X, how many actually were X
        # Recall = of all actual class X rows, how many did we correctly catch
        # F1 = harmonic mean of precision and recall — the overall quality score
        print("\n----- Evaluation Report -----")
        print(classification_report(
            
            y_test, y_pred,
            target_names=target_le.classes_ # Prints disorder names instead of numbers
            
        ))
        
        # Confusion matrix shows exactly where the model is getting confused
        # Rows = actual class, Columns = predicted class
        # Diagonal = correct predictions, everything off-diagonal = mistakes
        print("----- Confusion Matrix -----")
        print(confusion_matrix(y_test, y_pred))
        
    """
    save()
    Saves the trained XGBoost model and feature names to disk
    so it can be reloaded later without retraining.

    Input: path (string) - where to save the model file (e.g. "outputs/model.json")
    Output: None
    """
    def save(self, path: str):
        
        # Create the output directory if it doesn't exist yet
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # XGBoost has a built-in save method that writes to JSON
        self.model.save_model(path)
        
        # Save feature names alongside the model so load() can restore them
        # np.save writes a .npy binary file
        feature_path = path.replace(".json", "_features.npy")
        np.save(feature_path, self.feature_names)
        
        print(f"Model saved to: {path}")
        
    """
    load()
    Loads a previously saved model and feature names from disk.
    Call this instead of train() if the model is already trained.

    Input: path (string) - path to the saved model .json file
    Output: None
    """
    def load(self, path: str):
        
        # Load the XGBoost model back into self.model
        self.model.load_model(path)
        
        # Restore the feature names saved alongside the model
        # allow_pickle=True is required for loading Python object arrays
        feature_path = path.replace(".json", "_features.npy")
        self.feature_names = np.load(feature_path, allow_pickle=True).tolist()
        
        print(f"Model loaded from: {path}")
