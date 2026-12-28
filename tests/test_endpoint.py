"""Pruebas HTTP reales contra la API levantada en un puerto libre."""
import base64
import io
import json
import os
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest
import torch
import uvicorn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.main import app, cargar_clasificador
from tests import no_documentos

with open("data/synthetic_images/INE/INE_000.png", "rb") as f:
    IMAGEN = base64.b64encode(f.read()).decode()

CLIENTE = {
    "imagen_base64": IMAGEN,
    "edad": 35,
    "ingreso_mensual": 18000.0,
    "antiguedad_empleo_años": 4.0,
    "monto_solicitado": 20000.0,
    "tiene_buró_negativo": 0,
    "vivienda": "HIPOTECA",
    "destino": "EDUCACION",
}


@pytest.fixture(scope="module")
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        puerto = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, port=puerto, log_level="error"))
    hilo = threading.Thread(target=server.run, daemon=True)
    hilo.start()
    limite = time.time() + 20
    while not server.started:
        assert time.time() < limite, "La API no arrancó"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{puerto}/onboarding"
    server.should_exit = True
    hilo.join(timeout=10)


def post(url, **cambios):
    req = urllib.request.Request(
        url,
        data=json.dumps({**CLIENTE, **cambios}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_cliente_ideal_aprobado(url):
    status, r = post(url)
    assert status == 200
    assert r["tipo_documento"] == "INE"
    assert r["decision"] == "APROBADO"
    assert 0 <= r["probabilidad_impago"] < 0.15


def test_cliente_alto_riesgo_rechazado(url):
    _, r = post(url, edad=22, ingreso_mensual=1500, antiguedad_empleo_años=0.3,
                monto_solicitado=12000, tiene_buró_negativo=1,
                vivienda="RENTA", destino="MEDICO")
    assert r["decision"] == "RECHAZADO"


@pytest.mark.parametrize("cambio", [
    {"edad": -10},
    {"edad": 5},
    {"ingreso_mensual": -1},
    {"antiguedad_empleo_años": -3},
    {"ingreso_mensual": 0},
    {"vivienda": "CASTILLO"},
    {"destino": "CASINO"},
    {"dias_mora_historico": 90},  # campo retirado: no debe ignorarse en silencio
    {"monto_solicitado": -5000},
    {"monto_solicitado": 0},
    {"monto_solicitado": float("nan")},
    {"monto_solicitado": float("inf")},
    {"tiene_buró_negativo": 7},
])
def test_datos_imposibles_se_rechazan(url, cambio):
    status, _ = post(url, **cambio)
    assert status == 422


@pytest.mark.parametrize("cambio", [
    {"monto_solicitado": 1e9},
    {"ingreso_mensual": 500000},
    {"edad": 85},
])
def test_fuera_del_rango_entrenado_no_se_aprueba_solo(url, cambio):
    """El modelo no vio estos valores: debe decidir una persona."""
    status, r = post(url, **cambio)
    assert status == 200
    assert r["decision"] == "REVISIÓN MANUAL"


def test_imagen_invalida(url):
    status, _ = post(url, imagen_base64="no-es-una-imagen")
    assert status == 400


@pytest.mark.parametrize("generar", no_documentos.TODAS, ids=lambda f: f.__name__)
def test_imagen_que_no_es_documento_no_recibe_decision(url, generar):
    buffer = io.BytesIO()
    generar(random.Random(3)).save(buffer, format="PNG")
    status, r = post(url, imagen_base64=base64.b64encode(buffer.getvalue()).decode())
    assert status == 422
    assert "no parece" in r["detail"]
    assert "decision" not in r


def test_clasificador_se_carga_en_el_dispositivo_indicado():
    """Regresión: en CUDA el modelo se quedaba en CPU."""
    modelo, _ = cargar_clasificador(torch.device("meta"))
    assert {p.device.type for p in modelo.parameters()} == {"meta"}
