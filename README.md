# Task 14: Model Comparison & Best Model Selection

## 📌 Overview
This project demonstrates **model comparison and best model selection**, a critical step in real-world machine learning workflows.  
Multiple algorithms are trained on the **same dataset and same train–test split**, evaluated using consistent metrics, and compared objectively to select the **best-performing and best-generalizing model**.

This task mirrors how **industry ML teams choose production models**.

---

## 🛠 Tools & Technologies
- Python  
- Pandas  
- Scikit-learn  
- Matplotlib  

*(Alternatives: MLflow / Weights & Biases for experiment tracking)*

---

## 📊 Dataset
Dataset used (one of the following):
- Titanic Survival Dataset  
- Breast Cancer Dataset  
- Credit Card Fraud Dataset  

Target variable: Binary classification (`0 / 1`)

---

## 📂 Project Structure
task-14-model-comparison/
│
├── data/
│ └── dataset.csv
│
├── notebooks/
│ └── Task14_Model_Comparison.ipynb
│
├── models/
│ └── best_model.pkl
│
├── visuals/
│ └── model_comparison.png
│
├── README.md
└── requirements.txt


---

## 🔹 Step 1: Load Dataset & Preprocess (Once)

```python
import pandas as pd

df = pd.read_csv("dataset.csv")

X = df.drop("target", axis=1)
y = df["target"]
Preprocessing (encoding, scaling, missing values) is done once and reused for all models to ensure fair comparison.

🔹 Step 2: Train-Test Split (Same for All Models)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
🔹 Step 3: Train Multiple Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel="rbf", probability=True)
}
🔹 Step 4: Evaluate All Models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred)
    })

results_df = pd.DataFrame(results)
results_df
🔹 Step 5: Model Comparison Table
Example output:

Model	Accuracy	Precision	Recall	F1-score
Logistic Regression	0.80	0.78	0.75	0.76
Decision Tree	0.82	0.79	0.77	0.78
Random Forest	0.86	0.84	0.81	0.82
SVM	0.85	0.83	0.80	0.81
🔹 Step 6: Performance Comparison Plot
import matplotlib.pyplot as plt

results_df.set_index("Model")[["Accuracy", "F1-score"]].plot(kind="bar")
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
🔹 Step 7: Train vs Test Generalization Check
best_model = models["Random Forest"]

train_score = best_model.score(X_train, y_train)
test_score = best_model.score(X_test, y_test)

print("Train Accuracy:", train_score)
print("Test Accuracy:", test_score)
✔ Small gap → good generalization
❌ Large gap → overfitting

🔹 Step 8: Select & Save Best Model
Selection criteria depends on business needs:

Fraud detection → Recall

Medical diagnosis → Recall + F1

Balanced classification → F1-score

import joblib

joblib.dump(best_model, "best_model.pkl")
