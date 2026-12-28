# Smart Onboarding Pipeline 🏦🤖

[![DevSecOps Pipeline](https://github.com/Gusmal02/smart-onboarding-cv/actions/workflows/devsecops_pipeline.yml/badge.svg)](https://github.com/Gusmal02/smart-onboarding-cv/actions)

Pipeline de onboarding inteligente para servicios financieros que combina
**visión artificial** y **modelo de riesgo crediticio** en un solo endpoint REST.

## Problema que resuelve

Los procesos tradicionales de apertura de crédito requieren validación manual
de documentos y evaluación de riesgo por separado, generando tiempos de
onboarding de días y alto costo operativo.

Este pipeline automatiza ambos pasos en una sola llamada API — aplicable
directamente a procesos de crédito en instituciones financieras.

## Arquitectura — Sistema Neuro-Simbólico en 3 Capas

Imagen del documento + Datos del cliente

↓

┌─────────────────────────────────────┐

│  CAPA 1 — NEURONAL                  │

│  MobileNetV2 (Transfer Learning)    │

│  Clasificador de documentos         │

│  INE / CURP / Comprobante /         │

│  Estado de cuenta                   │

│  Accuracy: 98% (test sintético)     │

└─────────────────┬───────────────────┘

↓

┌─────────────────────────────────────┐

│  CAPA 2 — PROBABILÍSTICA            │

│  LightGBM — Scoring crediticio      │

│  Bajo / Medio / Alto riesgo         │

│  AUC: 0.90 (test)                   │

└─────────────────┬───────────────────┘

↓

┌─────────────────────────────────────┐

│  CAPA 3 — SIMBÓLICA                 │

│  Motor de reglas de negocio         │

│  APROBADO / REVISIÓN / RECHAZADO    │

└─────────────────────────────────────┘

## Stack Tecnológico

| Componente | Tecnología |
|---|---|
| Visión Artificial | PyTorch + MobileNetV2 (Transfer Learning) |
| Modelo de Riesgo | LightGBM |
| API REST | FastAPI + Uvicorn |
| Contenedorización | Docker (usuario no-root) |
| CI/CD + SAST | GitHub Actions + Bandit |
| Gestión de entorno | uv (Astral) |
| Testing | pytest (62 pruebas: unitarias, HTTP y de calidad de modelos) |

## Métricas

Miden si el pipeline aprende y generaliza con los datos disponibles, no su
rendimiento con documentos o clientes reales (ver [Limitaciones](#limitaciones)).
`train.py` las guarda en [`models/metrics.json`](models/metrics.json).

### Clasificador de documentos (imágenes sintéticas)

| Conjunto | Accuracy |
|---|---|
| Validación (misma distribución) | 0.99 |
| Test (disposición no vista al entrenar) | **0.98** |

El color es aleatorio en todas las clases, así que el modelo debe fijarse en el
contenido (foto, código, gráfica o tabla) y no en un atajo visual.

**Imágenes que no son documentos.** Antes de clasificar, la imagen se compara con
las de entrenamiento y se descarta si no se parece a ninguna. Se probó con fotos
reales, formas, tableros, ruido y formularios de otro tipo, que nunca se usan al
entrenar. Se admite el 99.5% de los documentos de test.

### Modelo de riesgo

Entrenado con [Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)
(licencia CC0, 32,581 registros), incluido en `datasets/`. Predice la
probabilidad de impago.

| Control de sobreajuste | AUC |
|---|---|
| Entrenamiento | 0.90 |
| Validación cruzada (5 particiones) | 0.89 |
| Test | **0.90** |

| Nivel (test) | Probabilidad de impago | Clientes | Impago observado |
|---|---|---|---|
| Bajo Riesgo | menos de 15% | 63% | 5.6% |
| Riesgo Medio | 15% a 50% | 25% | 26.8% |
| Alto Riesgo | 50% o más | 13% | 93.0% |

- Los cortes de 15% y 50% son de ejemplo: fijarlos es una decisión de negocio
  (`riesgo.py`).
- Se excluyen `loan_grade` y `loan_int_rate`: ya contienen la evaluación del
  prestamista. Con ellas el AUC sube a 0.94, pero sería una fuga de información.

## Limitaciones

- Las imágenes son sintéticas: el clasificador no se ha probado con documentos
  reales, y es probable que descarte muchos por no parecerse a los de entrenamiento.
- No verifica la autenticidad del documento ni que pertenezca al cliente.
- El autor del dataset de riesgo indica que sus columnas simulan datos de buró, y
  no son de México. Los importes están en la moneda del dataset, no en pesos.
- Usarlo en producción exigiría datos propios, análisis de sesgo (la edad es una
  variable del modelo) y monitoreo.

## Validación de entradas

- Datos imposibles (edad menor de 18, montos negativos, NaN…): la API responde **422**.
- Imágenes que no parecen un documento admitido: también **422**, sin decisión de
  crédito, y se pide otra foto.
- Valores posibles pero fuera del rango de entrenamiento (por ejemplo, un monto
  mayor de 35,000): nunca se aprueban solos, pasan a **REVISIÓN MANUAL**.

## Instalación y ejecución local

```bash
# 1. Clonar repositorio
git clone https://github.com/Gusmal02/smart-onboarding-cv
cd smart-onboarding-cv

# 2. Crear entorno e instalar dependencias
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt

# 3. Generar imágenes sintéticas
python generate_data.py

# 4. Entrenar modelos
python train.py

# 5. Levantar API
uvicorn api.main:app --reload
```

## Ejecución con Docker

```bash
# Antes, genera los datos y entrena (pasos 3 y 4): la imagen copia models/
docker build -t smart-onboarding-cv .
docker run -p 8000:8000 smart-onboarding-cv
```

## Pruebas unitarias

```bash
pytest tests/ -v
# 62 passed (requiere haber ejecutado antes los pasos 3 y 4)
```

## Ejemplo de uso

```json
POST /onboarding

{
  "imagen_base64": "<base64>",
  "edad": 35,
  "ingreso_mensual": 18000,
  "antiguedad_empleo_años": 4.0,
  "monto_solicitado": 20000,
  "tiene_buró_negativo": 0,
  "vivienda": "HIPOTECA",
  "destino": "EDUCACION"
}

Respuesta:
{
  "tipo_documento": "INE",
  "confianza_documento": 0.9645,
  "perfil_riesgo": "Bajo Riesgo",
  "probabilidad_impago": 0.0365,
  "decision": "APROBADO",
  "motivo": "Documento válido y perfil de bajo riesgo"
}
```

## Documentación interactiva

Con la API corriendo, accede a:

http://localhost:8000/docs