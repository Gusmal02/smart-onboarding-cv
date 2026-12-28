# Smart Onboarding Pipeline 🏦🤖

[![DevSecOps Pipeline](https://github.com/Gusmal02/smart-onboarding-cv/actions/workflows/devsecops_pipeline.yml/badge.svg)](https://github.com/Gusmal02/smart-onboarding-cv/actions)

Pipeline de onboarding inteligente para servicios financieros que combina
**visión artificial** y **modelo de riesgo crediticio** en un solo endpoint REST.

## Problema que resuelve

Los procesos tradicionales de apertura de crédito requieren validación manual
de documentos y evaluación de riesgo por separado, generando tiempos de
onboarding de días y alto costo operativo.

Este pipeline automatiza ambos pasos en una sola llamada API — aplicable
directamente a procesos de crédito en instituciones financieras como Banco Azteca.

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

│  Accuracy: 83% — F1 macro: 0.82     │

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
| Testing | pytest (45 pruebas: unitarias, HTTP y de calidad de modelos) |

## Métricas

Todas se calculan con datos **sintéticos**: miden si el pipeline aprende y
generaliza, no su rendimiento con documentos o clientes reales.
`train.py` las guarda en [`models/metrics.json`](models/metrics.json).

### Clasificador de documentos

| Conjunto | Accuracy |
|---|---|
| Validación (misma distribución) | 0.99 |
| Test (disposición no vista al entrenar) | **0.98** |

El color es aleatorio en todas las clases, así que el modelo debe fijarse en el
contenido (foto, código, gráfica o tabla) y no en un atajo visual.

### Modelo de riesgo (test, 2,000 clientes)

| Perfil | Precision | Recall | F1 |
|---|---|---|---|
| Bajo Riesgo | 0.91 | 0.88 | 0.89 |
| Riesgo Medio | 0.80 | 0.78 | 0.79 |
| Alto Riesgo | 0.71 | 0.86 | 0.78 |
| **Promedio macro** | **0.81** | **0.84** | **0.82** |

| Control de sobreajuste | F1 macro |
|---|---|
| Entrenamiento | 0.86 |
| Validación cruzada (5 particiones) | 0.83 ± 0.01 |
| Test | 0.82 |
| Techo alcanzable | 0.86 |

Las etiquetas incluyen ruido a propósito, porque un impago nunca se explica solo
con estas variables. El techo es lo que lograría la fórmula exacta sin ruido.

## Validación de entradas

- Datos imposibles (edad menor de 18, montos negativos, NaN…): la API responde **422**.
- Valores posibles pero fuera del rango de entrenamiento (por ejemplo, un monto
  mayor de 150,000): nunca se aprueban solos, pasan a **REVISIÓN MANUAL**.

## Instalación y ejecución local

```bash
# 1. Clonar repositorio
git clone https://github.com/Gusmal02/smart-onboarding-cv
cd smart-onboarding-cv

# 2. Crear entorno e instalar dependencias
uv venv
.venv\Scripts\activate
uv pip install -r requirements.txt

# 3. Generar datos sintéticos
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
# 45 passed (requiere haber ejecutado antes los pasos 3 y 4)
```

## Ejemplo de uso

```json
POST /onboarding

{
  "imagen_base64": "<base64>",
  "edad": 35,
  "ingreso_mensual": 18000,
  "antiguedad_empleo_años": 4.0,
  "num_creditos_activos": 1,
  "dias_mora_historico": 0,
  "monto_solicitado": 20000,
  "tiene_buró_negativo": 0
}

Respuesta:
{
  "tipo_documento": "INE",
  "confianza_documento": 0.952,
  "perfil_riesgo": "Bajo Riesgo",
  "probabilidades_riesgo": {
    "bajo_riesgo": 0.9999,
    "riesgo_medio": 0.0001,
    "alto_riesgo": 0.0
  },
  "decision": "APROBADO",
  "motivo": "Documento válido y perfil de bajo riesgo"
}
```

## Documentación interactiva

Con la API corriendo, accede a:

http://localhost:8000/docs