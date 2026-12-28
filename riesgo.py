"""
Datos, variables y niveles del modelo de riesgo.
Lo usan train.py y la API, para que ambos calculen las variables igual.

Fuente: Credit Risk Dataset (CC0)
https://www.kaggle.com/datasets/laotse/credit-risk-dataset
"""

import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = "datasets/credit_risk_dataset.csv"
RANDOM_SEED = 42

VIVIENDA = {"RENT": "RENTA", "MORTGAGE": "HIPOTECA", "OWN": "PROPIA", "OTHER": "OTRO"}
DESTINO = {
    "EDUCATION": "EDUCACION",
    "MEDICAL": "MEDICO",
    "VENTURE": "NEGOCIO",
    "PERSONAL": "PERSONAL",
    "DEBTCONSOLIDATION": "CONSOLIDACION_DEUDA",
    "HOMEIMPROVEMENT": "MEJORAS_HOGAR",
}
NUMERICAS = ["edad", "ingreso_mensual", "antiguedad_empleo_años", "monto_solicitado"]

# Probabilidad de impago a partir de la cual empieza cada nivel. Es una decisión
# de negocio: bajar los cortes aprueba a menos clientes y reduce los impagos.
CORTE_MEDIO = 0.15
CORTE_ALTO = 0.50
PERFILES = ["Bajo Riesgo", "Riesgo Medio", "Alto Riesgo"]


def cargar_datos() -> pd.DataFrame:
    """Lee el dataset, lo limpia y lo traduce a los nombres de la API.

    Descarta loan_grade y loan_int_rate: las fija el prestamista después de
    evaluar al cliente, así que usarlas sería una fuga de información.
    """
    crudo = pd.read_csv(DATASET_PATH).drop_duplicates()
    df = pd.DataFrame({
        "edad": crudo["person_age"],
        "ingreso_mensual": crudo["person_income"] / 12,
        "antiguedad_empleo_años": crudo["person_emp_length"],
        "monto_solicitado": crudo["loan_amnt"],
        "tiene_buró_negativo": (crudo["cb_person_default_on_file"] == "Y").astype(int),
        "vivienda": crudo["person_home_ownership"].map(VIVIENDA),
        "destino": crudo["loan_intent"].map(DESTINO),
        "impago": crudo["loan_status"],
    })
    imposible = (df["edad"] > 100) | (df["antiguedad_empleo_años"] > df["edad"] - 14)
    return df[~imposible].drop_duplicates().reset_index(drop=True)


def separar(df: pd.DataFrame):
    """Partición fija train/test (80/20)."""
    return train_test_split(df, test_size=0.2, random_state=RANDOM_SEED, stratify=df["impago"])


def construir_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERICAS + ["tiene_buró_negativo"]].copy()
    X["monto_sobre_ingreso"] = df["monto_solicitado"] / df["ingreso_mensual"]
    X["vivienda"] = pd.Categorical(df["vivienda"], categories=list(VIVIENDA.values()))
    X["destino"] = pd.Categorical(df["destino"], categories=list(DESTINO.values()))
    return X


def perfil(prob_impago: float) -> str:
    return PERFILES[int(prob_impago >= CORTE_MEDIO) + int(prob_impago >= CORTE_ALTO)]
