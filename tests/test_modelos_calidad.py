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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import documentos
import generate_data as g
import riesgo
import train as t
from tests import no_documentos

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


# ── Detección de imágenes que no son documentos ────────────────────────────────
def tasa_admitidas(modelo, imgs):
    from api.main import cargar_referencia
    lote = torch.stack([t.transform_eval(i) for i in imgs])
    with torch.no_grad():
        admitidas = documentos.es_documento(
            documentos.extraer_features(modelo, lote), cargar_referencia(torch.device("cpu"))
        )
    return admitidas.float().mean().item()


@pytest.mark.parametrize("generar", no_documentos.TODAS, ids=lambda f: f.__name__)
def test_no_documentos_se_descartan(clasificador, generar):
    rng = random.Random(SEMILLA_NUEVA)
    assert tasa_admitidas(clasificador, [generar(rng) for _ in range(20)]) <= 0.05


def test_documentos_validos_se_admiten(clasificador):
    rng = random.Random(SEMILLA_NUEVA)
    imgs = [g.generar_imagen_documento(c, rng) for c in g.CLASES for _ in range(20)]
    assert tasa_admitidas(clasificador, imgs) >= 0.95


# ── Modelo de riesgo ───────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def riesgo_test():
    """Clientes de test (no usados al entrenar) y su probabilidad de impago."""
    with open("models/risk_model.pkl", "rb") as f:
        modelo = pickle.load(f)["modelo"]
    _, test = riesgo.separar(riesgo.cargar_datos())
    return test["impago"], modelo.predict_proba(riesgo.construir_features(test))[:, 1]


def test_datos_de_riesgo_sin_duplicados_ni_imposibles():
    df = riesgo.cargar_datos()
    assert not df.duplicated().any()
    assert df["edad"].max() <= 100
    assert not (df["antiguedad_empleo_años"] > df["edad"] - 14).any()


def test_train_y_test_de_riesgo_no_se_mezclan():
    train, test = riesgo.separar(riesgo.cargar_datos())
    assert not set(train.index) & set(test.index)


def test_riesgo_no_usa_columnas_con_fuga():
    """Calificación y tasa ya contienen la evaluación del prestamista."""
    df = riesgo.cargar_datos()
    assert not {"loan_grade", "loan_int_rate"} & set(df.columns)


def test_riesgo_ordena_bien_a_los_clientes(riesgo_test):
    y, prob = riesgo_test
    assert roc_auc_score(y, prob) >= 0.87


def test_probabilidad_de_impago_calibrada(riesgo_test):
    """La probabilidad media debe parecerse a la tasa real de impago."""
    y, prob = riesgo_test
    assert abs(prob.mean() - y.mean()) < 0.02


def test_cada_nivel_tiene_mas_impago_que_el_anterior(riesgo_test):
    y, prob = riesgo_test
    niveles = np.array([riesgo.perfil(p) for p in prob])
    bajo, medio, alto = (y[niveles == n].mean() for n in riesgo.PERFILES)
    assert bajo < 0.08 < medio < 0.5 < alto


def test_riesgo_sin_sobreajuste():
    with open("models/metrics.json", encoding="utf-8") as f:
        m = json.load(f)["riesgo"]
    assert m["train_auc"] - m["test_auc"] < 0.03


@pytest.mark.parametrize("prob, nivel", [
    (0.0, "Bajo Riesgo"), (0.1499, "Bajo Riesgo"),
    (0.15, "Riesgo Medio"), (0.4999, "Riesgo Medio"),
    (0.50, "Alto Riesgo"), (1.0, "Alto Riesgo"),
])
def test_cortes_de_perfil(prob, nivel):
    assert riesgo.perfil(prob) == nivel
