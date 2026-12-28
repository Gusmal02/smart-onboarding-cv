"""
Smart Onboarding Pipeline — API REST
Endpoint único que recibe imagen + datos del cliente
y devuelve clasificación de documento + perfil de riesgo
"""

import os
import pickle
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import base64
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

import documentos
import riesgo

# ── Configuración ──────────────────────────────────────────────────────────────
CLASES_DOC = ["INE", "CURP", "COMPROBANTE_DOMICILIO", "ESTADO_CUENTA"]
MODELOS_DIR = "models"

app = FastAPI(
    title="Smart Onboarding Pipeline",
    description="""
    Pipeline de onboarding inteligente para servicios financieros.
    Combina visión artificial para clasificación de documentos
    con modelo de riesgo crediticio basado en LightGBM.
    
    Desarrollado como prueba de concepto aplicable a procesos
    de apertura de crédito en instituciones financieras.
    """,
    version="1.0.0",
)


# ── Carga de modelos ───────────────────────────────────────────────────────────
def cargar_clasificador(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v2(weights=None)
    model.classifier = nn.Sequential(
        nn.Dropout(0.2),
        nn.Linear(model.last_channel, 4),
    )
    model.load_state_dict(
        torch.load(
            os.path.join(MODELOS_DIR, "doc_classifier.pth"),
            map_location="cpu",
            weights_only=True,
        )
    )
    model = model.to(device)
    model.eval()
    return model, device


def cargar_referencia(device):
    """Imágenes de referencia para descartar lo que no es un documento."""
    return torch.load(
        os.path.join(MODELOS_DIR, "doc_reference.pth"),
        map_location=device,
        weights_only=True,
    )


def cargar_modelo_riesgo():
    with open(os.path.join(MODELOS_DIR, "risk_model.pkl"), "rb") as f:
        paquete = pickle.load(f)  # nosec B301
    return paquete["modelo"], paquete["rango"]


# Carga al iniciar
print("Cargando modelos...")
clf_doc, device = cargar_clasificador()
referencia_doc = cargar_referencia(device)
clf_riesgo, RANGO_ENTRENADO = cargar_modelo_riesgo()
print("✅ Modelos listos")

# Transform para inferencia
transform_inferencia = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ── Schemas ────────────────────────────────────────────────────────────────────
class ClienteRequest(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        json_schema_extra={
            "example": {
                "imagen_base64": "<base64 de imagen de documento>",
                "edad": 35,
                "ingreso_mensual": 15000.0,
                "antiguedad_empleo_años": 3.5,
                "monto_solicitado": 20000.0,
                "tiene_buró_negativo": 0,
                "vivienda": "HIPOTECA",
                "destino": "EDUCACION",
            }
        },
    )

    imagen_base64: str
    edad: int = Field(ge=18, le=120)
    ingreso_mensual: float = Field(gt=0)
    antiguedad_empleo_años: float = Field(ge=0, le=100)
    monto_solicitado: float = Field(gt=0)
    tiene_buró_negativo: int = Field(ge=0, le=1)
    vivienda: Literal[tuple(riesgo.VIVIENDA.values())]
    destino: Literal[tuple(riesgo.DESTINO.values())]


class OnboardingResponse(BaseModel):
    tipo_documento: str
    confianza_documento: float
    perfil_riesgo: str
    probabilidad_impago: float
    decision: str
    motivo: str


# ── Motor de decisión ──────────────────────────────────────────────────────────
def tomar_decision(tipo_doc: str, perfil_riesgo: str, confianza: float) -> tuple:
    """
    Capa simbólica: reglas de negocio sobre las predicciones del modelo.
    Inspirado en arquitectura neuro-simbólica.
    """
    if confianza < 0.7:
        return "REVISIÓN MANUAL", "Documento con baja confianza de clasificación"

    if tipo_doc not in ["INE", "CURP"]:
        return "REVISIÓN MANUAL", "Se requiere INE o CURP como documento principal"

    if perfil_riesgo == "Alto Riesgo":
        return "RECHAZADO", "Perfil de alto riesgo crediticio detectado"

    if perfil_riesgo == "Riesgo Medio":
        return "REVISIÓN MANUAL", "Perfil de riesgo medio requiere validación adicional"

    return "APROBADO", "Documento válido y perfil de bajo riesgo"


def campos_fuera_de_rango(cliente: ClienteRequest) -> list:
    """Campos con valores que el modelo de riesgo no vio al entrenarse."""
    return [
        campo
        for campo, (minimo, maximo) in RANGO_ENTRENADO.items()
        if not minimo <= getattr(cliente, campo) <= maximo
    ]


# ── Errores de validación ──────────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
def datos_invalidos(_request, exc: RequestValidationError):
    """Responde 422 sin repetir el valor recibido (NaN/inf no son JSON válido)."""
    errores = [{k: e[k] for k in ("type", "loc", "msg")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errores})


# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "proyecto": "Smart Onboarding Pipeline",
        "version": "1.0.0",
        "modelos": ["MobileNetV2 (Transfer Learning)", "LightGBM"],
        "endpoint_principal": "/onboarding",
        "documentacion": "/docs",
    }


@app.post("/onboarding", response_model=OnboardingResponse)
def onboarding(cliente: ClienteRequest):
    """
    Endpoint principal del pipeline.
    Recibe imagen del documento + datos del cliente.
    Devuelve clasificación, perfil de riesgo y decisión automatizada.
    """
    # ── Clasificación de documento ─────────────────────────────────────────
    try:
        img_bytes = base64.b64decode(cliente.imagen_base64)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Imagen base64 inválida")

    tensor = transform_inferencia(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = documentos.extraer_features(clf_doc, tensor)
        if not documentos.es_documento(features, referencia_doc).item():
            raise HTTPException(
                status_code=422,
                detail="La imagen no parece un documento admitido "
                       "(INE, CURP, comprobante de domicilio o estado de cuenta). "
                       "Envía otra foto.",
            )
        logits = clf_doc(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        idx_doc = probs.argmax().item()
        confianza_doc = probs[idx_doc].item()
        tipo_documento = CLASES_DOC[idx_doc]

    # ── Perfil de riesgo ───────────────────────────────────────────────────
    datos = pd.DataFrame([cliente.model_dump(exclude={"imagen_base64"})])
    prob_impago = float(clf_riesgo.predict_proba(riesgo.construir_features(datos))[0, 1])
    perfil_riesgo = riesgo.perfil(prob_impago)

    # ── Decisión neuro-simbólica ───────────────────────────────────────────
    decision, motivo = tomar_decision(tipo_documento, perfil_riesgo, confianza_doc)

    fuera = campos_fuera_de_rango(cliente)
    if decision == "APROBADO" and fuera:
        decision = "REVISIÓN MANUAL"
        motivo = f"Valores fuera del rango evaluable: {', '.join(fuera)}"

    return OnboardingResponse(
        tipo_documento=tipo_documento,
        confianza_documento=round(confianza_doc, 4),
        perfil_riesgo=perfil_riesgo,
        probabilidad_impago=round(prob_impago, 4),
        decision=decision,
        motivo=motivo,
    )


@app.get("/health")
def health():
    return {"status": "ok", "modelos_cargados": True}
