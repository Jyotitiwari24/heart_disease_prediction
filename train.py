import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# Load dataset
data = pd.read_csv("heart_disease_data.csv")

# Split features and target
X = data.drop(columns="target")
Y = data["target"]

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Models
lr_model = LogisticRegression()
rf_model = RandomForestClassifier()

# Train models
lr_model.fit(X_train, Y_train)
rf_model.fit(X_train, Y_train)

# Predictions
lr_pred = lr_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# Accuracy
print("Logistic Regression Accuracy:", accuracy_score(Y_test, lr_pred))
print("Random Forest Accuracy:", accuracy_score(Y_test, rf_pred))

# Save best model (Random Forest usually performs better)
pickle.dump(rf_model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))