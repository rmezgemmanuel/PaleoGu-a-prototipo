import unittest

import chatbot_paleontologia as chatbot
from modelo_visual import particionar_indices


class PruebasPaleoGuia(unittest.TestCase):
    def test_clasificacion_de_intencion_conocida(self):
        intencion, confianza = chatbot.detectar_intencion(
            "¿Qué estudia la paleontología?"
        )
        self.assertEqual(intencion, "que_es_paleontologia")
        self.assertGreater(confianza, 0)

    def test_mensaje_sin_terminos_reconocibles(self):
        intencion, confianza = chatbot.detectar_intencion("que y de")
        self.assertEqual(intencion, "desconocida")
        self.assertEqual(confianza, 0.0)

    def test_evaluacion_textual_devuelve_metricas_y_matriz(self):
        resultados = chatbot.evaluar_clasificador_texto()
        self.assertGreaterEqual(resultados["accuracy"], 0)
        self.assertLessEqual(resultados["accuracy"], 1)
        self.assertEqual(
            len(resultados["matriz_confusion"]),
            len(resultados["clases"]),
        )

    def test_consulta_visual_sin_ruta_pide_imagen(self):
        resultado = chatbot.generar_respuesta("clasifica esta imagen")
        self.assertEqual(resultado.intencion, "clasificar_imagen")
        self.assertIn("ruta local", resultado.respuesta)

    def test_particion_visual_no_solapa_y_cubre_todos_los_indices(self):
        etiquetas = [clase for clase in range(5) for _ in range(20)]
        train_idx, val_idx, test_idx = particionar_indices(etiquetas)
        train_set, val_set, test_set = map(
            set, (train_idx, val_idx, test_idx)
        )
        self.assertFalse(train_set & val_set)
        self.assertFalse(train_set & test_set)
        self.assertFalse(val_set & test_set)
        self.assertEqual(
            train_set | val_set | test_set,
            set(range(len(etiquetas))),
        )


if __name__ == "__main__":
    unittest.main()
