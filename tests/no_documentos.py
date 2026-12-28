"""Imágenes que no son documentos admitidos. Ninguna se usa al entrenar."""
import numpy as np
from PIL import Image, ImageDraw
from sklearn.datasets import load_sample_images

import generate_data as g

TAM = (400, 250)
FOTOS = [Image.fromarray(i) for i in load_sample_images().images]


def foto(rng):
    """Recorte de una fotografía real (paisaje o flor)."""
    img = rng.choice(FOTOS)
    w = rng.randint(150, 500)
    h = int(w * 0.625)
    x, y = rng.randint(0, img.width - w), rng.randint(0, img.height - h)
    return img.crop((x, y, x + w, y + h)).resize(TAM)


def formas(rng):
    img = Image.new("RGB", TAM, g.color_aleatorio(rng))
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(2, 10)):
        x, y = rng.randint(0, 350), rng.randint(0, 200)
        figura = rng.choice([draw.ellipse, draw.rectangle])
        figura([x, y, x + rng.randint(20, 150), y + rng.randint(20, 150)], fill=g.color_aleatorio(rng))
    return img


def tablero(rng):
    k = rng.randint(10, 40)
    casillas = np.add.outer(np.arange(TAM[1]) // k, np.arange(TAM[0]) // k) % 2
    return Image.fromarray((casillas * 255).astype(np.uint8)).convert("RGB")


def otro_formulario(rng):
    """Documento con encabezado y campos, pero de un tipo no admitido."""
    img = Image.new("RGB", TAM, (245, 245, 240))
    draw = ImageDraw.Draw(img)
    titulo = rng.choice(["ACTA DE NACIMIENTO", "CONTRATO", "FACTURA"])
    g._texto(draw, (20, 13), titulo, 16, g.color_aleatorio(rng))
    g._campos(draw, rng, 25, rng.randint(180, 370), 65, 5)
    return img


def color_liso(rng):
    return Image.new("RGB", TAM, g.color_aleatorio(rng))


def ruido(rng):
    pixeles = np.random.default_rng(rng.getrandbits(32)).integers(0, 255, (TAM[1], TAM[0], 3))
    return Image.fromarray(pixeles.astype(np.uint8))


TODAS = [foto, formas, tablero, otro_formulario, color_liso, ruido]
