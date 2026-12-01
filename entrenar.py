"""Entrena y evalúa el clasificador del challenge con una división 80/20."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


BASE = Path(__file__).resolve().parent
FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]


def main():
    datos = pd.read_csv(BASE / "sensores_planta.csv")
    columnas = FEATURES + ["estado"]
    if set(datos.columns) != set(columnas):
        raise ValueError(f"El CSV debe contener exactamente estas columnas: {columnas}")
    iniciales = len(datos)
    datos = datos.dropna().copy()
    for columna in columnas:
        datos[columna] = pd.to_numeric(datos[columna], errors="raise")
    if len(datos) < 30:
        raise ValueError("Se requieren al menos 30 registros completos.")
    if set(datos["estado"].unique()) != {0, 1, 2}:
        raise ValueError("La columna estado debe incluir únicamente las clases 0, 1 y 2.")
    if (datos[FEATURES] < 0).any().any():
        raise ValueError("Las lecturas del dataset no pueden ser negativas.")
    if datos["estado"].value_counts().min() < 2:
        raise ValueError("Cada estado necesita al menos dos registros.")

    X = datos[FEATURES]
    y = datos["estado"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    modelo = RandomForestClassifier(n_estimators=200, random_state=42)
    modelo.fit(X_train, y_train)
    predicciones = modelo.predict(X_test)
    precision = accuracy_score(y_test, predicciones)

    print(f"Registros leídos: {iniciales}; completos: {len(datos)}")
    print(f"Registros por estado: {y.value_counts().sort_index().to_dict()}")
    print(f"Entrenamiento: {len(X_train)}; prueba: {len(X_test)} (80/20)")
    print(f"Precisión del modelo (Accuracy): {precision * 100:.2f}%")
    print("Matriz de confusión (filas: real; columnas: predicción; estados 0, 1, 2):")
    print(confusion_matrix(y_test, predicciones, labels=[0, 1, 2]))
    if precision < 0.80:
        raise RuntimeError("Accuracy inferior al 80%; revisar los datos antes de exportar.")
    destino = BASE / "modelo_mantenimiento.pkl"
    joblib.dump(modelo, destino)
    print(f"Modelo exportado: {destino.name}")
    print("Resultado académico sobre un dataset pequeño y sintético; no valida uso industrial.")


if __name__ == "__main__":
    main()
