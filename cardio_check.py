
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv(__file__ + "/../cardio_cleaned.csv", sep=";", engine="python")


FEATURES = [
    "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active"
]

X = df[FEATURES]
y = df["cardio"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train model
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

model.fit(X_train, y_train)

# Evaluate model
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]

print("\n========== MODEL EVALUATION ==========")
print(f"Training records: {len(X_train):,}")
print(f"Testing records:  {len(X_test):,}")
print(f"Precision: {precision_score(y_test, y_pred):.2%}")
print(f"Recall:    {recall_score(y_test, y_pred):.2%}")
print(f"F1-Score:  {f1_score(y_test, y_pred):.2%}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_probability):.2%}")

# Enter patient details
print("\n========== CARDIO CHECK ==========")
print("Enter Patient Details")

age = float(input("Age in years: "))
gender = int(input("Gender (1 or 2): "))
height = float(input("Height in cm: "))
weight = float(input("Weight in kg: "))
ap_hi = float(input("Systolic blood pressure: "))
ap_lo = float(input("Diastolic blood pressure: "))
cholesterol = int(input("Cholesterol (1, 2 or 3): "))
gluc = int(input("Glucose (1, 2 or 3): "))
smoke = int(input("Smoking (0=No, 1=Yes): "))
alco = int(input("Alcohol (0=No, 1=Yes): "))
active = int(input("Physical activity (0=No, 1=Yes): "))

# Create patient data
patient = pd.DataFrame(
    [[age, gender, height, weight, ap_hi, ap_lo,
      cholesterol, gluc, smoke, alco, active]],
    columns=FEATURES
)

# Predict cardiovascular disease
prediction = model.predict(patient)[0]
probability = model.predict_proba(patient)[0][1]

print("\n========== CARDIO CHECK RESULT ==========")
print("Prediction:", "Disease detected" if prediction == 1 else "No disease detected")
print(f"Disease probability: {probability:.2%}")

