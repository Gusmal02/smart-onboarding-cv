"""
Detección de imágenes que no son un documento admitido.
Lo usan train.py y la API.

El clasificador siempre elige una de sus clases, aunque reciba una foto
cualquiera. Por eso se compara cada imagen con las de entrenamiento: si no se
parece a ninguna, se descarta.
"""

import torch
import torch.nn.functional as F

VECINOS = 5
# El umbral se fija para admitir al 99% de los documentos de validación
COBERTURA = 0.99


def extraer_features(model, imgs):
    """Vector que resume cada imagen, normalizado para comparar por similitud."""
    return F.normalize(model.features(imgs).mean((2, 3)), dim=1)


def distancia(features, base):
    """Distancia media a las imágenes de entrenamiento más parecidas."""
    return torch.cdist(features, base).topk(VECINOS, largest=False).values.mean(1)


def crear_referencia(features_train, features_val):
    """El umbral se fija con validación: no usa ejemplos de no documentos."""
    umbral = torch.quantile(distancia(features_val, features_train), COBERTURA).item()
    return {"base": features_train, "umbral": umbral}


def es_documento(features, referencia):
    return distancia(features, referencia["base"]) <= referencia["umbral"]
