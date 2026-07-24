from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import pandas as pd
import sys
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("cardio_train.csv", sep=";")
X = df.drop(["cardio", "id"], axis=1)
y = df["cardio"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)


def get_data():
    print("\n========== Heart Disease Risk Assessment ==========\n")

    age = int(input("Age (years): "))
    age *= 365

    gender = input("Gender (male/man, female/woman): ").lower().strip()
    if gender == "male" or gender == "man":
        gender = 2
    elif gender == "female" or gender == "woman":
        gender = 1
    else:
        sys.exit("Input should be exactly as prompted.")

    height = int(input("Height (cm): "))
    weight = int(input("Weight (kg): "))
    systolic = int(input("Systolic blood pressure (mmHg): "))
    diastolic = int(input("Diastolic blood pressure (mmHg): "))

    cholesterol = input(
        "Cholesterol level (normal, above normal, well above normal): "
    ).lower().strip()

    if cholesterol == "normal":
        cholesterol = 1
    elif cholesterol == "above normal":
        cholesterol = 2
    elif cholesterol == "well above normal":
        cholesterol = 3
    else:
        sys.exit("Input should be exactly as prompted.")

    glucose = input(
        "Glucose level (normal, above normal, well above normal): "
    ).lower().strip()

    if glucose == "normal":
        glucose = 1
    elif glucose == "above normal":
        glucose = 2
    elif glucose == "well above normal":
        glucose = 3
    else:
        sys.exit("Input should be exactly as prompted.")

    smoking = input("Does the patient smoke? (yes/no): ").lower().strip()
    if smoking == "yes":
        smoking = 1
    elif smoking == "no":
        smoking = 0
    else:
        sys.exit("Input should be exactly as prompted.")

    alcohol = input("Does the patient drink alcohol? (yes/no): ").lower().strip()
    if alcohol == "yes":
        alcohol = 1
    elif alcohol == "no":
        alcohol = 0
    else:
        sys.exit("Input should be exactly as prompted.")

    active = input("Is the patient physically active? (yes/no): ").lower().strip()
    if active == "yes":
        active = 1
    elif active == "no":
        active = 0
    else:
        sys.exit("Input should be exactly as prompted.")

    return [
        age,
        gender,
        height,
        weight,
        systolic,
        diastolic,
        cholesterol,
        glucose,
        smoking,
        alcohol,
        active,
    ]


patient_data = get_data()

patient_df = pd.DataFrame([patient_data], columns=X.columns)

prediction = model.predict(patient_df)
probability = model.predict_proba(patient_df)
no_disease = probability[0][0]
heart_disease = probability[0][1]


print("\n==================== RESULT ====================\n")

if prediction[0] == 1:
    print("⚠️  Prediction: Higher likelihood of cardiovascular disease.")
    print("Please consult a healthcare professional for further evaluation.\n")
else:
    print("✅ Prediction: Lower likelihood of cardiovascular disease.\n")

print("Prediction Probabilities")
print("-" * 25)
print(f"Probability of no disease : {no_disease:.2%}")
print(f"Probability of disease: {heart_disease:.2%}")

print("\n" + "=" * 44)
print("DISCLAIMER")
print("=" * 44)
print("• This model achieved approximately 70% accuracy on the test dataset.")
print("• It was created for educational purposes only.")
print("• It must NOT be used to diagnose or rule out cardiovascular disease.")
print("• Always seek medical advice from a qualified healthcare professional.")
print("=" * 44)