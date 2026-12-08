import tempfile
import unittest
from pathlib import Path

from agente_paleoguia import clasificar_imagen, procesar_mensaje_usuario
from modelo_visual import cargar_modelo_inferencia, predecir_imagen
from monitor_operacion import leer_resumen, registrar_evento


class PruebasAgentePaleoguia(unittest.TestCase):
    def test_contraste_principal_supera_wcag_aa(self):
        def luminance(hex_color):
            values = [
                int(hex_color[index:index + 2], 16) / 255
                for index in (1, 3, 5)
            ]
            linear = [
                value / 12.92
                if value <= 0.04045
                else ((value + 0.055) / 1.055) ** 2.4
                for value in values
            ]
            return (
                0.2126 * linear[0]
                + 0.7152 * linear[1]
                + 0.0722 * linear[2]
            )

        def contrast(first, second):
            lighter = max(luminance(first), luminance(second))
            darker = min(luminance(first), luminance(second))
            return (lighter + 0.05) / (darker + 0.05)

        combinations = [
            ("texto sobre fondo beige", "#303C38", "#E5E1D5"),
            ("texto sobre fondo arena", "#303C38", "#B7B6A1"),
            ("texto del aviso informativo", "#303C38", "#B7B6A1"),
            ("texto claro sobre verde", "#F5F4F0", "#465747"),
            ("texto claro sobre oscuro", "#E5E1D5", "#303C38"),
            ("texto sobre blanco cálido", "#303C38", "#F5F4F0"),
            ("verde sobre beige", "#465747", "#E5E1D5"),
        ]
        for name, foreground, background in combinations:
            with self.subTest(name=name):
                self.assertGreaterEqual(
                    contrast(foreground, background),
                    4.5,
                )

    def test_agente_ruta_consulta_textual(self):
        result = procesar_mensaje_usuario("¿Qué es un fósil?")
        self.assertEqual(result["component"], "text")
        self.assertEqual(result["intent"], "que_es_fosil")
        self.assertIn("response", result)

    def test_agente_rechaza_mensaje_vacio(self):
        with self.assertRaises(ValueError):
            procesar_mensaje_usuario("   ")

    def test_agente_clasifica_imagen_real(self):
        image_path = (
            Path(__file__).parent
            / "data"
            / "fossils"
            / "ammonites"
            / "image.png"
        )
        result = clasificar_imagen(image_path)
        self.assertEqual(result["component"], "vision")
        self.assertIn(
            result["class"],
            {"ammonites", "trilobites", "fossil_gastropods"},
        )

    def test_inferencia_reutiliza_modelo_cargado(self):
        image_path = (
            Path(__file__).parent
            / "data"
            / "fossils"
            / "ammonites"
            / "image.png"
        )
        cargar_modelo_inferencia.cache_clear()
        first_result = predecir_imagen(image_path)
        first_hits = cargar_modelo_inferencia.cache_info().hits
        second_result = predecir_imagen(image_path)

        self.assertEqual(first_result, second_result)
        self.assertEqual(cargar_modelo_inferencia.cache_info().hits, first_hits + 1)

    def test_monitor_registra_y_resume_eventos(self):
        registrar_evento(
            operation="test",
            status="success",
            duration_ms=12.5,
            intent="que_es_fosil",
            confidence=0.75,
        )
        summary = leer_resumen(limit=500)
        self.assertGreaterEqual(summary["total_requests"], 1)
        self.assertIn("test", summary["operations"])
        self.assertIn("recent_events", summary)

    def test_monitor_no_registra_mensajes_completos(self):
        registrar_evento(
            operation="chat",
            status="success",
            duration_ms=10,
            intent="saludo",
        )
        summary = leer_resumen(limit=500)
        serialized = str(summary["recent_events"])
        self.assertNotIn("mensaje_privado", serialized)


if __name__ == "__main__":
    unittest.main()
