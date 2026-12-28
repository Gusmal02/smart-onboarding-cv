"""
Suite de pruebas unitarias — Smart Onboarding Pipeline
Requiere haber ejecutado antes generate_data.py y train.py
"""
import os
import sys
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generate_data import IMGS_POR_CLASE


# ── Tests de generación de datos ───────────────────────────────────────────────
class TestGeneracionDatos:

    def test_imagenes_generadas(self):
        """Verifica que se generaron imágenes para cada clase."""
        clases = ["INE", "CURP", "COMPROBANTE_DOMICILIO", "ESTADO_CUENTA"]
        for clase in clases:
            ruta = f"data/synthetic_images/{clase}"
            assert os.path.exists(ruta), f"Carpeta faltante: {ruta}"
            imagenes = [f for f in os.listdir(ruta) if f.endswith(".png")]
            assert len(imagenes) == IMGS_POR_CLASE, \
                f"Se esperaban {IMGS_POR_CLASE} imágenes en {clase}, hay {len(imagenes)}"

    def test_imagenes_dimensiones(self):
        """Verifica que las imágenes tienen dimensiones correctas."""
        img = Image.open("data/synthetic_images/INE/INE_000.png")
        assert img.size == (400, 250), f"Dimensión incorrecta: {img.size}"
        assert img.mode == "RGB", f"Modo incorrecto: {img.mode}"


# ── Tests de modelos ───────────────────────────────────────────────────────────
class TestModelos:

    def test_modelo_doc_existe(self):
        """Verifica que el modelo de documentos fue guardado."""
        assert os.path.exists("models/doc_classifier.pth"), \
            "Modelo clasificador no encontrado"

    def test_modelo_riesgo_existe(self):
        """Verifica que el modelo de riesgo fue guardado."""
        assert os.path.exists("models/risk_model.pkl"), \
            "Modelo de riesgo no encontrado"


# ── Tests de lógica de negocio ─────────────────────────────────────────────────
class TestLogicaNegocio:

    def setup_method(self):
        """Importa la función de decisión."""
        sys.path.insert(0, "api")
        from api.main import tomar_decision
        self.tomar_decision = tomar_decision

    def test_decision_aprobado(self):
        """Cliente ideal debe ser aprobado."""
        decision, _ = self.tomar_decision("INE", "Bajo Riesgo", 0.95)
        assert decision == "APROBADO"

    def test_decision_rechazado_alto_riesgo(self):
        """Alto riesgo debe ser rechazado."""
        decision, _ = self.tomar_decision("INE", "Alto Riesgo", 0.95)
        assert decision == "RECHAZADO"

    def test_decision_revision_baja_confianza(self):
        """Baja confianza en documento debe ir a revisión."""
        decision, _ = self.tomar_decision("INE", "Bajo Riesgo", 0.50)
        assert decision == "REVISIÓN MANUAL"

    def test_decision_revision_documento_invalido(self):
        """Documento que no es INE/CURP debe ir a revisión."""
        decision, _ = self.tomar_decision("ESTADO_CUENTA", "Bajo Riesgo", 0.95)
        assert decision == "REVISIÓN MANUAL"

    def test_decision_revision_riesgo_medio(self):
        """Riesgo medio siempre va a revisión."""
        decision, _ = self.tomar_decision("INE", "Riesgo Medio", 0.95)
        assert decision == "REVISIÓN MANUAL"
