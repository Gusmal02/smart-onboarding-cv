"""
Generador de datos sintéticos para Smart Onboarding Pipeline
- Imágenes de documentos simuladas con PIL
- Dataset tabular de perfiles de riesgo crediticio

El color NO depende de la clase: cada documento se distingue por su contenido
(foto, código, gráfica o tabla), para que el clasificador no aprenda un atajo.
"""

import colorsys
import os
import random
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# ── Configuración ──────────────────────────────────────────────────────────────
CLASES = ["INE", "CURP", "COMPROBANTE_DOMICILIO", "ESTADO_CUENTA"]
TITULOS = {
    "INE": ["INSTITUTO NACIONAL ELECTORAL", "CREDENCIAL PARA VOTAR"],
    "CURP": ["CLAVE ÚNICA DE REGISTRO", "CONSTANCIA DE LA CURP"],
    "COMPROBANTE_DOMICILIO": ["RECIBO DE LUZ", "RECIBO DE AGUA", "RECIBO DE TELÉFONO"],
    "ESTADO_CUENTA": ["ESTADO DE CUENTA", "RESUMEN DE MOVIMIENTOS"],
}
IMG_DIR = "data/synthetic_images"
IMG_TEST_DIR = "data/synthetic_images_test"
CSV_PATH = "data/synthetic_clients.csv"
IMGS_POR_CLASE = 200
IMGS_TEST_POR_CLASE = 50
N_CLIENTES = 10000
RANDOM_SEED = 42

# Posición del elemento principal. La del test nunca aparece al entrenar.
DISPOSICIONES_TRAIN = ("izquierda", "derecha")
DISPOSICION_TEST = "centro"

# Desviación del ruido que se suma al puntaje de riesgo: representa todo lo que
# influye en un impago y no está en las variables.
RUIDO_RIESGO = 0.7


# ── Generador de imágenes ──────────────────────────────────────────────────────
def color_aleatorio(rng: random.Random) -> tuple:
    r, g, b = colorsys.hsv_to_rgb(rng.random(), rng.uniform(0.2, 0.9), rng.uniform(0.3, 0.8))
    return int(r * 255), int(g * 255), int(b * 255)


def _texto(draw, xy, texto, tam, fill):
    # La fuente incluida en PIL no tiene acentos: É -> E
    texto = unicodedata.normalize("NFD", texto).encode("ascii", "ignore").decode()
    draw.text(xy, texto, fill=fill, font=ImageFont.load_default(tam))


def _campos(draw, rng, x0, x1, y0, n):
    """Renglones etiqueta + dato, comunes a varios documentos."""
    etiquetas = rng.sample(["NOMBRE", "FECHA", "FOLIO", "DIRECCIÓN", "SEXO", "VIGENCIA"], n)
    for i, etiqueta in enumerate(etiquetas):
        y = y0 + i * 32
        _texto(draw, (x0, y), etiqueta, 9, (90, 90, 90))
        largo = rng.uniform(0.5, 1.0) * (x1 - x0)
        draw.line([x0, y + 17, x0 + largo, y + 17], fill=(60, 60, 60), width=3)


def _foto(draw, rng, x, y, color):
    """INE: fotografía con rostro y firma."""
    draw.rectangle([x, y, x + 90, y + 110], fill=(215, 215, 215), outline=color, width=2)
    piel = rng.choice([(224, 180, 150), (190, 140, 105), (140, 95, 70), (160, 160, 160)])
    draw.ellipse([x + 12, y + 72, x + 78, y + 145], fill=(70, 70, 80))
    draw.rectangle([x, y + 111, x + 90, y + 146], fill=(250, 250, 250))
    draw.ellipse([x + 26, y + 18, x + 64, y + 72], fill=piel)
    firma = [(x + 5 + i * 8, y + 128 + rng.randint(-9, 9)) for i in range(11)]
    draw.line(firma, fill=(30, 30, 90), width=2)


def _codigo(draw, rng, x, y):
    """CURP: código bidimensional."""
    for i in range(16):
        for j in range(16):
            if rng.random() < 0.5:
                draw.rectangle([x + i * 6, y + j * 6, x + i * 6 + 5, y + j * 6 + 5], fill=(20, 20, 20))


def _grafica(draw, rng, x, y, color):
    """Comprobante: barras de consumo."""
    draw.line([x, y, x, y + 100, x + 130, y + 100], fill=(60, 60, 60), width=2)
    for i in range(6):
        alto = rng.randint(20, 90)
        draw.rectangle([x + 8 + i * 20, y + 100 - alto, x + 21 + i * 20, y + 99], fill=color)


def _tabla(draw, rng, x, y):
    """Estado de cuenta: tabla de movimientos."""
    for i in range(rng.randint(7, 9)):
        yy = y + i * 16
        if i % 2 == 0:
            draw.rectangle([x, yy, x + 230, yy + 15], fill=(226, 226, 226))
        _texto(draw, (x + 4, yy + 2), f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}", 10, (50, 50, 50))
        draw.line([x + 50, yy + 8, x + rng.randint(90, 145), yy + 8], fill=(90, 90, 90), width=3)
        _texto(draw, (x + 165, yy + 2), f"${rng.randint(100, 99999):,}", 10, (50, 50, 50))


def generar_imagen_documento(clase: str, rng: random.Random, color=None, disposicion=None) -> Image.Image:
    """Genera una imagen sintética que simula un documento oficial."""
    w, h = 400, 250
    color = color or color_aleatorio(rng)
    disposicion = disposicion or rng.choice(DISPOSICIONES_TRAIN)
    fondo = tuple(rng.randint(228, 255) for _ in range(3))
    img = Image.new("RGB", (w, h), color=fondo)
    draw = ImageDraw.Draw(img)

    # Encabezado: el estilo tampoco depende de la clase
    titulo = rng.choice(TITULOS[clase])
    estilo = rng.choice(["banda", "linea", "borde"])
    if estilo == "banda":
        draw.rectangle([0, 0, w, 45], fill=color)
        _texto(draw, (20, 13), titulo, 16, (255, 255, 255))
    else:
        _texto(draw, (20, 13), titulo, 16, color)
        if estilo == "linea":
            draw.line([15, 42, w - 15, 42], fill=color, width=3)
        else:
            draw.rectangle([4, 4, w - 5, h - 5], outline=color, width=4)

    ancho = {"INE": 90, "CURP": 96, "COMPROBANTE_DOMICILIO": 130, "ESTADO_CUENTA": 230}[clase]
    x = {"izquierda": 22, "derecha": w - ancho - 22, "centro": (w - ancho) // 2}[disposicion]
    x += rng.randint(-8, 8)
    y = 62 + rng.randint(-5, 8)

    # Campos en el espacio que deja libre el elemento principal
    if disposicion == "izquierda":
        lados = [(x + ancho + 20, w - 25)]
    elif disposicion == "derecha":
        lados = [(25, x - 20)]
    else:
        lados = [(20, x - 15), (x + ancho + 15, w - 20)]
    # Una o dos columnas en cualquier clase, para que la densidad de renglones
    # tampoco delate el tipo de documento
    if len(lados) == 1 and lados[0][1] - lados[0][0] > 180 and rng.random() < 0.5:
        x0, x1 = lados[0]
        medio = (x0 + x1) // 2
        lados = [(x0, medio - 10), (medio + 10, x1)]
    for x0, x1 in lados:
        _campos(draw, rng, x0, x1, 65, rng.randint(3, 5))

    if clase == "INE":
        _foto(draw, rng, x, y, color)
    elif clase == "CURP":
        _codigo(draw, rng, x, y)
        clave = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ0123456789") for _ in range(18))
        _texto(draw, (x - 20, y + 115), clave, 13, (20, 20, 20))
    elif clase == "COMPROBANTE_DOMICILIO":
        _grafica(draw, rng, x, y, color)
        _texto(draw, (x, y + 115), f"TOTAL ${rng.randint(100, 5000):,}", 18, (30, 30, 30))
    else:
        _tabla(draw, rng, x, y)

    # Defectos de captura: rotación, enfoque, luz y ruido
    img = img.rotate(rng.uniform(-10, 10), resample=Image.Resampling.BILINEAR, fillcolor=fondo)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.0)))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.7, 1.15))
    ruido = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, 12), (h, w, 3))
    return Image.fromarray((np.asarray(img) + ruido).clip(0, 255).astype(np.uint8))


def generar_dataset_imagenes():
    """Genera el set de entrenamiento y el de test (con disposición no vista)."""
    print("Generando imágenes sintéticas...")
    for carpeta, n, disposicion, seed in (
        (IMG_DIR, IMGS_POR_CLASE, None, RANDOM_SEED),
        (IMG_TEST_DIR, IMGS_TEST_POR_CLASE, DISPOSICION_TEST, RANDOM_SEED + 1),
    ):
        rng = random.Random(seed)
        for clase in CLASES:
            clase_dir = os.path.join(carpeta, clase)
            os.makedirs(clase_dir, exist_ok=True)
            for i in range(n):
                img = generar_imagen_documento(clase, rng, disposicion=disposicion)
                img.save(os.path.join(clase_dir, f"{clase}_{i:03d}.png"))
        print(f"✅ {len(CLASES) * n} imágenes generadas en {carpeta}/")


# ── Generador de perfiles de riesgo ───────────────────────────────────────────
def puntaje_riesgo(df: pd.DataFrame) -> pd.Series:
    """Puntaje según reglas de negocio (mayor = más riesgo)."""
    return (
        2 * (df["ingreso_mensual"] < 5000)
        + 3 * (df["dias_mora_historico"] > 30)
        + 2 * (df["tiene_buró_negativo"] == 1)
        + 1 * (df["num_creditos_activos"] > 4)
        + 1 * (df["antiguedad_empleo_años"] < 1)
        + 2 * (df["monto_solicitado"] / df["ingreso_mensual"].clip(lower=1) > 5)
    )


def _perfil(puntaje) -> np.ndarray:
    """0 = bajo (≤2), 1 = medio (3 a 5), 2 = alto (≥6)."""
    return np.digitize(puntaje, [2.5, 5.5])


def perfil_sin_ruido(df: pd.DataFrame) -> np.ndarray:
    """Predicción ideal: marca el techo que puede alcanzar cualquier modelo."""
    return _perfil(puntaje_riesgo(df))


def crear_clientes(n: int, seed: int) -> pd.DataFrame:
    """Crea clientes sintéticos con su perfil de riesgo (con ruido)."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "edad": rng.integers(18, 70, n),
        "ingreso_mensual": rng.exponential(8000, n).clip(2000, 80000),
        "antiguedad_empleo_años": rng.exponential(3, n).clip(0, 30),
        "num_creditos_activos": rng.integers(0, 8, n),
        "dias_mora_historico": rng.exponential(15, n).clip(0, 180),
        # 0=INE, 1=CURP, 2=Comprobante, 3=Estado de cuenta
        "tipo_documento": rng.choice(4, n, p=[0.6, 0.2, 0.1, 0.1]),
        "monto_solicitado": rng.exponential(15000, n).clip(1000, 150000),
        "tiene_buró_negativo": rng.choice(2, n, p=[0.75, 0.25]),
    })
    df["perfil_riesgo"] = _perfil(puntaje_riesgo(df) + rng.normal(0, RUIDO_RIESGO, n))
    return df


def generar_dataset_clientes(n: int = N_CLIENTES) -> pd.DataFrame:
    """Genera y guarda el dataset tabular de clientes."""
    df = crear_clientes(n, RANDOM_SEED)
    os.makedirs("data", exist_ok=True)
    df.to_csv(CSV_PATH, index=False)

    dist = df["perfil_riesgo"].value_counts()
    print(f"✅ Dataset de {n} clientes generado en {CSV_PATH}")
    print(f"   Bajo riesgo:  {dist.get(0, 0)} clientes")
    print(f"   Riesgo medio: {dist.get(1, 0)} clientes")
    print(f"   Alto riesgo:  {dist.get(2, 0)} clientes")
    return df


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("Smart Onboarding Pipeline — Generador de Datos")
    print("=" * 50)
    generar_dataset_imagenes()
    generar_dataset_clientes()
    print("\n✅ Datos listos. Ejecuta train.py para entrenar los modelos.")
