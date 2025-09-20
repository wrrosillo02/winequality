import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

df = pd.read_csv("winequality-red-selected-missing.csv")

df.isnull().sum()

imputer = SimpleImputer(strategy='median')
df = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

df.isnull().sum()
X = df.drop(['quality'], axis=1)
y = (df['quality'] >= 7).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = model.score(X_test_scaled, y_test)

print(f"Accuracy Score: {accuracy}")
print("Classification Report:")
print(classification_report(y_test, y_pred))

joblib.dump(model, 'wine_quality_model.joblib')
joblib.dump(scaler, 'scaler.joblib')

['scaler.joblib']
