"""
Pruebas de calidad y generalización de los modelos entrenados.
Usan datos nuevos (otra semilla), nunca vistos durante el entrenamiento.
"""
import json
import os
import pickle
import random
import sys

import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import generate_data as g
import train as t

SEMILLA_NUEVA = 2024
ROJO, AZUL = (180, 30, 30), (30, 80, 180)


# ── Datos ──────────────────────────────────────────────────────────────────────
def test_el_color_no_identifica_la_clase():
    """Cada clase debe aparecer con muchos colores distintos."""
    rng = random.Random(0)
    for clase in g.CLASES:
        tonos = {g.color_aleatorio(rng) for _ in range(20)}
        assert len(tonos) > 10, clase


def test_misma_semilla_genera_la_misma_imagen():
    a = g.generar_imagen_documento("INE", random.Random(1))
    b = g.generar_imagen_documento("INE", random.Random(1))
    assert a.tobytes() == b.tobytes()


def test_etiquetas_de_riesgo_tienen_ruido():
    """La etiqueta no puede ser una copia exacta de la fórmula."""
    df = g.crear_clientes(5000, seed=SEMILLA_NUEVA)
    coincide = (g.perfil_sin_ruido(df) == df["perfil_riesgo"]).mean()
    assert 0.75 < coincide < 0.97


# ── Entrenamiento ──────────────────────────────────────────────────────────────
def test_train_y_validacion_no_comparten_transform_ni_imagenes():
    train_ds, val_ds = t.crear_datasets()
    assert train_ds.transform is t.transform_train
    assert val_ds.transform is t.transform_eval
    rutas_train = {ruta for ruta, _ in train_ds.samples}
    rutas_val = {ruta for ruta, _ in val_ds.samples}
    assert rutas_train and rutas_val
    assert not rutas_train & rutas_val


# ── Clasificador de documentos ─────────────────────────────────────────────────
@pytest.fixture(scope="module")
def clasificador():
    from api.main import cargar_clasificador
    return cargar_clasificador(torch.device("cpu"))[0]


def accuracy_documentos(modelo, por_clase=25, **kwargs):
    rng = random.Random(SEMILLA_NUEVA)
    aciertos = []
    for idx, clase in enumerate(g.CLASES):
        imgs = [g.generar_imagen_documento(clase, rng, **kwargs) for _ in range(por_clase)]
        with torch.no_grad():
            pred = modelo(torch.stack([t.transform_eval(i) for i in imgs])).argmax(1)
        aciertos.append((pred == idx).float().mean().item())
    return float(np.mean(aciertos))


@pytest.mark.parametrize("color", [ROJO, AZUL, (90, 90, 90)])
def test_clasificador_no_depende_del_color(clasificador, color):
    """Con todas las clases del mismo color debe seguir distinguiéndolas."""
    assert accuracy_documentos(clasificador, color=color) >= 0.85


def test_clasificador_generaliza_a_disposicion_no_vista(clasificador):
    acc = accuracy_documentos(clasificador, disposicion=g.DISPOSICION_TEST)
    assert acc >= 0.80


# ── Modelo de riesgo ───────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def riesgo():
    with open("models/risk_model.pkl", "rb") as f:
        modelo = pickle.load(f)
    df = g.crear_clientes(5000, seed=SEMILLA_NUEVA)
    return df, modelo.predict(df[t.FEATURES])


def test_riesgo_se_acerca_al_techo_alcanzable(riesgo):
    """El ruido impone un máximo: la fórmula sin ruido. El modelo debe rozarlo."""
    df, pred = riesgo
    y = df["perfil_riesgo"]
    techo = f1_score(y, g.perfil_sin_ruido(df), average="macro")
    assert f1_score(y, pred, average="macro") >= techo - 0.05


def test_riesgo_detecta_alto_riesgo(riesgo):
    df, pred = riesgo
    assert recall_score(df["perfil_riesgo"], pred, labels=[2], average=None)[0] >= 0.75


def test_riesgo_sin_sobreajuste():
    with open("models/metrics.json", encoding="utf-8") as f:
        m = json.load(f)["riesgo"]
    assert m["train_f1_macro"] - m["test_f1_macro"] < 0.05
