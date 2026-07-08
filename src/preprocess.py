"""
preprocess.py - By Umbra Ortiz [aka, @Umbee]

Preprocess - Forms the data for the model to make it model-ready!
In essence, preprocessing loads and cleans up the data so when the model trains on that
data, there's no null values.
"""

# Necessary imports
import pandas as pd
from sklearn.preprocessing import LabelEncoder

DROP_COLUMNS = [
    
    "Patient First Name",
    "Family Name",
    "Father's name",
    "Institute Name",
    "Disorder Subclass",
    "Patient Id",
    "Mother's age",
    "Father's age",
    "Location of Institute",
    "Parental consent",
]

# Columns that are strictly Yes/No — map directly to 1/0
BINARY_COLUMNS = [
    
    "Genes in mother's side",
    "Inherited from father",
    "Maternal gene",
    "Paternal gene",
    "Folic acid details (peri-conceptional)",
    "H/O serious maternal illness",
    "Assisted conception IVF/ART",
    "History of anomalies in previous pregnancies",
    "Place of birth",
    "Birth defects",
    "Status",
    "Respiratory Rate (breaths/min)",
    "Heart Rate (rates/min",
    "Follow-up",
    
]

# Columns with more than two categories - LabelEncoder assigns each
# unique value an integer (i.e: 'Gender' = 0, 'Birth asphyxia' = 1, etc.)
LABEL_ENCODER_COLUMNS = [
    
    "Gender",
    "Birth asphyxia",
    "Autopsy shows birth defect (if applicable)",
    "H/O radiation exposure (x-ray)",
    "H/O substance abuse",
    "Blood test result",
    "Symptom 1",
    "Symptom 2",
    "Symptom 3",
    "Symptom 4",
    "Symptom 5",
    
]

"""
load_and_clean()
Function will load the data from the train.csv file, then
clean that file by removing bad rows and useless columns.

Input: File Path as string
Output: Cleaned DataFrame
"""
def load_and_clean(path: str) -> pd.DataFrame:
    
    # Takes file path
    df = pd.read_csv(path)
    
    # Drop rows where target is null - can't train on unlabeled data
    df = df.dropna(subset=["Genetic Disorder"])
    
    # Drop columns with no predictive signal
    existing_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=existing_drop)
    
    return df

"""
impute_missing()
Fills in any remaining null values in the dataframe after cleaning.
Numeric columns get filled with the median, categorical columns get
filled with the most frequent value (mode).

Input: Cleaned DataFrame
Output: DataFrame with no null values
"""
def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    
    # select_dtypes separates columns by their data type
    # "number" catches ints and floats (Patient Age, Blood cell count, etc.)
    # "object" catches strings (Gender, Status, Yes/No columns, etc.)
    numerical_columns = df.select_dtypes(include="number").columns
    categorical_columns = df.select_dtypes(include="str").columns
    
    for column in numerical_columns:
        # Median is safer than mean for medical data — 
        # extreme values (like very high blood cell counts) won't skew it
        df[column] = df[column].fillna(df[column].median())
        
    for column in categorical_columns:
        # mode() returns a Series so we grab the first value with [0]
        # This fills with whatever value appears most often in that column
        df[column] = df[column].fillna(df[column].mode()[0])
        
    return df

"""
encode_features()
Converts all remaining string/categorical columns into numbers
so XGBoost can work with them. Binary Yes/No columns get mapped
to 1/0 directly. Multi-category columns get LabelEncoded.
The target column (Genetic Disorder) is encoded separately so
we can reverse it later to get the disorder name back.

Input: Imputed DataFrame
Output: Fully numeric DataFrame, plus the target LabelEncoder
"""
def encode_features(df: pd.DataFrame):
    
    # Binary columns (Yes = 1, No = 0)
    # Any value that isn't a 'yes' gets mapped to 0
    # Will handle edge cases like '-' or 'Not Applicable' safely
    for column in BINARY_COLUMNS:
        if column in df.columns:
            df[column] = (df[column] == "Yes").astype(int)
            
    # Multi-category columns (LabelEncoder)
    # Fits a new encoder per column and transforms in place
    le = LabelEncoder()
    for column in LABEL_ENCODER_COLUMNS:
        if column in df.columns:
            df[column] = le.fit_transform(df[column].astype(str))
            
    # Target column (Separate LabelEncoder)
    # We keep this encoder (target_le) so we can later call
    # target_le.inverse_transform([2]) to get "Single-gene inheritance diseases"
    # instead of just the number 2
    target_le = LabelEncoder()
    df["Genetic Disorder"] = target_le.fit_transform(df["Genetic Disorder"])
    
    return df, target_le

"""
split_features_target()
Separates the dataframe into X (features the model learns from)
and y (the target label the model is trying to predict).
This is the final step before handing data to the model.

Input: Fully encoded DataFrame
Output: X as a DataFrame of features, y as a Series of integer labels
"""
def split_features_target(df: pd.DataFrame):
    
    # X is everything, except target column
    X = df.drop(columns=["Genetic Disorder"])
    
    # Y is just the target column (0,1,2,etc.)
    y = df["Genetic Disorder"]
    
    return X, y