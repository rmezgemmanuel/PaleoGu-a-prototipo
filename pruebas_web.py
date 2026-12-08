import io
import unittest
from pathlib import Path
from unittest.mock import patch

import app as app_module


app = app_module.app


class PruebasWebPaleoGuia(unittest.TestCase):
    def setUp(self):
        app.config.update(TESTING=True)
        self.client = app.test_client()

    def test_raiz_identifica_api_y_interfaz_streamlit(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["service"], "PaleoGuía API")
        self.assertEqual(data["interface"], "http://localhost:8501")

    def test_estado_api(self):
        response = self.client.get("/api/status")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["text_model_ready"])

    def test_chat_api_valida_mensaje(self):
        response = self.client.post(
            "/api/chat",
            json={"message": "¿Qué es un fósil?"},
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["intent"], "que_es_fosil")
        self.assertIn("response", data)

    def test_chat_api_rechaza_mensaje_vacio(self):
        response = self.client.post(
            "/api/chat",
            json={"message": ""},
        )
        self.assertEqual(response.status_code, 400)

    def test_clasificacion_requiere_imagen(self):
        response = self.client.post("/api/classify-image")
        self.assertEqual(response.status_code, 400)
        self.assertIn("imagen", response.get_json()["error"].lower())

    def test_clasificacion_rechaza_extension_invalida(self):
        response = self.client.post(
            "/api/classify-image",
            data={"image": (io.BytesIO(b"texto"), "archivo.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_clasificacion_acepta_imagen_real(self):
        image_path = (
            Path(__file__).parent
            / "data"
            / "fossils"
            / "ammonites"
            / "image.png"
        )
        with image_path.open("rb") as image_file:
            response = self.client.post(
                "/api/classify-image",
                data={"image": (image_file, "image.png")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn(data["class"], {
            "ammonites",
            "trilobites",
            "fossil_gastropods",
        })

    def test_api_metrics_devuelve_resumen(self):
        response = self.client.get("/api/metrics")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertIn("total_requests", data)
        self.assertIn("success_rate", data)

    def test_api_limited_rate_requests_per_ip(self):
        app_module._rate_limits.clear()
        try:
            with patch.object(app_module, "RATE_LIMIT_CHAT", 1):
                first = self.client.post(
                    "/api/chat",
                    json={"message": "¿Qué es un fósil?"},
                )
                second = self.client.post(
                    "/api/chat",
                    json={"message": "¿Qué es un fósil?"},
                )
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 429)
        finally:
            app_module._rate_limits.clear()


if __name__ == "__main__":
    unittest.main()
