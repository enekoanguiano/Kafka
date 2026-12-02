import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib



df = pd.read_csv("transactions.csv")

# Regla artificial para fraude:
# Montos altos + edad baja + tarjeta crédito + algunos países (BR, EN) → más probabilidad


# ---------------------------------------------------------------------
# 2. Preprocesamiento
# ---------------------------------------------------------------------

# Descartar la columna de ID (no es útil para el modelo)
df = df.drop("transaction_id", axis=1)

# One-hot encoding
df_encoded = pd.get_dummies(df, columns=["card_type", "country"], drop_first=True)

X = df_encoded.drop("fraud", axis=1)
y = df_encoded["fraud"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------------------
# 3. Entrenar modelo
# ---------------------------------------------------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# ---------------------------------------------------------------------
# 4. Evaluación
# ---------------------------------------------------------------------
y_pred = model.predict(X_test)
print("=== Classification Report ===")
print(classification_report(y_test, y_pred))

# ---------------------------------------------------------------------
# 5. Guardar modelo en .pkl
# ---------------------------------------------------------------------
joblib.dump(model, "fraud_model.pkl")
print("Modelo guardado en 'fraud_model.pkl'")



