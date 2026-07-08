"""
main.py - By Umbra Ortiz [aka, @Umbee]

Entry point for the Genetic Disorder Prediction Model.
Ties together preprocessing, training, evaluation, and prediction.
"""
import pandas as pd
from src.preprocess import load_and_clean, impute_missing, encode_features, split_features_target
from src.model import GeneticDisorderClassifier
from src.predict import predict_from_csv, predict_from_input

# Paths
TRAIN_PATH = "data/train.csv"
MODEL_PATH = "outputs/model.json"

# Step 1: Preprocess
print("Loading and preprocessing data...")
df = load_and_clean(TRAIN_PATH)
df = impute_missing(df)
df, target_le = encode_features(df)
X, y = split_features_target(df)

# Step 2: Train
# train() internally handles the train/test split, SMOTE, and validation split
clf = GeneticDisorderClassifier()
clf.train(X, y)

# Step 3: Evaluate
# clf.X_test and clf.y_test were held out inside train() before SMOTE
# so this is an honest evaluation on real unmodified patient data
clf.evaluate(clf.X_test, clf.y_test, target_le)

# Step 4: Save
clf.save(MODEL_PATH)

"""# Step 5: User prediction
print("\nHow would you like to run a prediction?")
print("  1. Enter patient data manually")
print("  2. Load a CSV file")
choice = input("Choice (1 or 2): ").strip()

if choice == "1":
    predict_from_input(clf, target_le)
elif choice == "2":
    path = input("CSV file path: ").strip()
    predict_from_csv(path, clf, target_le)
else:
    print("Invalid choice.")"""

# Check what the model's feature importances look like
# This tells us which features are actually doing the heavy lifting
importances = clf.model.feature_importances_
feature_importance_df = pd.DataFrame({
    "feature": X.columns,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTop 15 most important features:")
print(feature_importance_df.head(15).to_string())