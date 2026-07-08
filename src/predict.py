"""
predict.py - By Umbra Ortiz [aka, @Umbee]

Handles user input and formats the final prediction output.
Accepts either a CSV file or manual text input from the user,
runs it through preprocessing and the trained model, then
prints the predicted disorder and SHAP-based explanation.
"""
import pandas as pd
from src.preprocess import impute_missing, encode_features
from src.model import GeneticDisorderClassifier

# Maps each feature name to a plain English medical description
# Used to translate model internals into human-readable explanations
FEATURE_DESCRIPTIONS = {
    "Genes in mother's side":                       "a family history of genetic conditions on the maternal side",
    "Inherited from father":                         "a paternal genetic inheritance pattern",
    "Maternal gene":                                 "a gene variant detected on the maternal line",
    "Paternal gene":                                 "a gene variant detected on the paternal line",
    "Patient Age":                                   "the patient's age at time of assessment",
    "Blood cell count (mcL)":                        "an abnormal blood cell count",
    "White Blood cell count (thousand per microliter)": "an abnormal white blood cell count",
    "Status":                                        "the patient's current clinical status",
    "Respiratory Rate (breaths/min)":                "an abnormal respiratory rate",
    "Heart Rate (rates/min":                         "an abnormal heart rate",
    "Birth asphyxia":                                "oxygen deprivation at birth",
    "Autopsy shows birth defect (if applicable)":   "a confirmed birth defect on record",
    "Folic acid details (peri-conceptional)":        "folic acid intake around conception",
    "H/O serious maternal illness":                  "a history of serious illness in the mother",
    "H/O radiation exposure (x-ray)":               "a history of radiation exposure",
    "H/O substance abuse":                           "a history of substance abuse",
    "Assisted conception IVF/ART":                   "conception via assisted reproductive technology",
    "History of anomalies in previous pregnancies": "a history of anomalies in prior pregnancies",
    "Birth defects":                                 "the presence of birth defects",
    "Blood test result":                             "abnormal blood test results",
    "Gender":                                        "the patient's gender",
    "Place of birth":                                "the patient's place of birth",
    "Follow-up":                                     "the required level of clinical follow-up",
    "Symptom 1":                                     "a primary reported symptom",
    "Symptom 2":                                     "a secondary reported symptom",
    "Symptom 3":                                     "a third reported symptom",
    "Symptom 4":                                     "a fourth reported symptom",
    "Symptom 5":                                     "a fifth reported symptom",
    "No. of previous abortion":                      "a history of previous pregnancy losses",
    "Test 1":                                        "results from diagnostic test 1",
    "Test 2":                                        "results from diagnostic test 2",
    "Test 3":                                        "results from diagnostic test 3",
    "Test 4":                                        "results from diagnostic test 4",
    "Test 5":                                        "results from diagnostic test 5",
}

# Maps each disorder to a brief clinical description
# Shown at the top of the explanation so the reader understands the diagnosis
DISORDER_DESCRIPTIONS = {
    "Mitochondrial genetic inheritance disorders":
        "a group of conditions caused by mutations in mitochondrial DNA, "
        "affecting how cells produce energy. These disorders are inherited "
        "exclusively through the maternal line.",
    "Multifactorial genetic inheritance disorders":
        "conditions caused by a combination of genetic and environmental factors "
        "such as lifestyle, nutrition, and exposure history. No single gene is "
        "responsible — multiple influences contribute to the risk.",
    "Single-gene inheritance diseases":
        "conditions caused by a mutation in a single specific gene, inherited "
        "through either the maternal or paternal line following classic "
        "Mendelian inheritance patterns.",
}

"""
format_explanation()
Formats the prediction and SHAP feature impacts into a thorough,
human-readable medical explanation paragraph; Translates feature
names and SHAP directions into clinical language.

Input: predicted_label (string), explanation (list of (feature, shap_value) tuples)
Output: formatted explanation string ready to print
"""
def format_explanation(predicted_label, explanation):
    
    lines = []
    lines.append(f"\n--- Prediction Result ---")
    lines.append(f"Predicted Disorder: {predicted_label}\n")
    
    # Pull the clinical description for this disorder
    disorder_description = DISORDER_DESCRIPTIONS.get(predicted_label, "a genetic disorder.")
    lines.append(f"--- What This Means ---")
    lines.append(f"{predicted_label} is {disorder_description}\n")
    
    # Build the explanation paragraph from SHAP values
    # Separate features into those that supported vs. contradicted the prediction
    supporting = []
    contradicting = []
    
    for feature, shap_val in explanation:
        # Get the plain English description of this feature
        # Fall back to the raw feature name if not in our map
        description = FEATURE_DESCRIPTIONS.get(feature, feature)
        strength = abs(shap_val)
        
        if strength > 0.15:
            impact = "strongly"
        elif strength > 0.05:
            impact = "moderately"
        else:
            impact = "slightly"
        
        if shap_val > 0:
            supporting.append(f"{description} ({impact} supported this classification)")
        else:
            contradicting.append(f"{description} ({impact} contradicted this classification)")
    
    # Build a natural paragraph from the two lists
    lines.append("--- Clinical Reasoning ---")
    
    explanation_parts = []
    
    if supporting:
        supporting_str = ", ".join(supporting[:-1])
        if len(supporting) > 1:
            supporting_str += f", and {supporting[-1]}"
        else:
            supporting_str = supporting[0]
        explanation_parts.append(
            f"The following clinical indicators supported this diagnosis: {supporting_str}."
        )
    
    if contradicting:
        contradicting_str = ", ".join(contradicting[:-1])
        if len(contradicting) > 1:
            contradicting_str += f", and {contradicting[-1]}"
        else:
            contradicting_str = contradicting[0]
        explanation_parts.append(
            f"However, some factors were less consistent with this diagnosis: {contradicting_str}."
        )
    
    explanation_parts.append(
        f"Taken together, the overall pattern of these indicators most closely "
        f"aligns with {predicted_label}. This assessment should be reviewed "
        f"by a qualified medical professional before any clinical decisions are made."
    )
    
    lines.append(" ".join(explanation_parts))
    
    return "\n".join(lines)

"""
predict_from_csv()
Loads a CSV file of patient data, preprocesses each row, and
prints a prediction + explanation for every patient.

Input: csv_path (string), clf (trained GeneticDisorderClassifier),
       target_le (LabelEncoder from encode_features())
Output: None - prints results to console
"""
def predict_from_csv(csv_path: str, clf: GeneticDisorderClassifier, target_le):
    
    print(f"\nLoading patient data from: {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Drop identifier columns that have no predictive signal
    # Same ones removed during training
    drop_cols = ["Patient Id", "Patient First Name", "Family Name", 
                 "Father's name", "Institute Name", "Disorder Subclass",
                 "Mother's age", "Father's age", "Location of Institute",
                 "Parental consent"]
    existing_drop = [c for c in drop_cols if c in df.columns]
    df = df.drop(columns=existing_drop)
    
    # Impute missing values the same way as training data
    df = impute_missing(df)
    
    # Encode features — but test.csv has no target column so we
    # handle binary and label encoding manually without touching Genetic Disorder
    from src.preprocess import BINARY_COLUMNS, LABEL_ENCODER_COLUMNS
    from sklearn.preprocessing import LabelEncoder
    
    for col in BINARY_COLUMNS:
        if col in df.columns:
            df[col] = (df[col] == "Yes").astype(int)
    
    le = LabelEncoder()
    for col in LABEL_ENCODER_COLUMNS:
        if col in df.columns:
            df[col] = le.fit_transform(df[col].astype(str))
    
    print(f"Running predictions for {len(df)} patient(s)...\n")
    
    for i, (_, row) in enumerate(df.iterrows()):
        patient_row = pd.DataFrame([row])
        prediction = clf.predict(patient_row, target_le)
        explanation = clf.explain(patient_row, top_n=5)
        
        print(f"Patient {i + 1}:")
        print(format_explanation(prediction, explanation))
        print("-" * 60)
        
"""
predict_from_input()
Prompts the user to manually enter patient feature values
one by one, then runs a prediction on the entered data.

Input: clf (trained GeneticDisorderClassifier),
       target_le (LabelEncoder from encode_features())
Output: None - prints result to console
"""
def predict_from_input(clf: GeneticDisorderClassifier, target_le):
    
    print("\nEnter patient details below.")
    print("Press Enter to skip a field (will default to 0).\n")
    
    # Build a dict of feature values by prompting for each one
    patient_dict = {}
    for feature in clf.feature_names:
        value = input(f"  {feature}: ").strip()
        
        # If the user skips a field, default to 0
        # If they enter a number, store it as float
        # If they enter text (like 'Yes'), store as-is — encode_features handles it
        if value == "":
            patient_dict[feature] = 0
        else:
            try:
                patient_dict[feature] = float(value)
            except ValueError:
                patient_dict[feature] = value
    
    prediction = clf.predict(patient_dict, target_le)
    explanation = clf.explain(patient_dict, top_n=5)
    
    print(format_explanation(prediction, explanation))