from __future__ import annotations

from pathlib import Path
from typing import Optional

from chatbot_paleontologia import generar_respuesta
from modelo_visual import predecir_imagen


def _nombre_clase_visual(clase: str) -> str:
    return {
        "ammonites": "amonite",
        "trilobites": "trilobite",
        "fossil_gastropods": "gasterópodo fósil",
    }.get(clase, clase.replace("_", " "))


def procesar_mensaje_usuario(
    mensaje: str,
    ruta_imagen: Optional[str | Path] = None,
) -> dict:
    mensaje = mensaje.strip()
    if not mensaje:
        raise ValueError("El mensaje no puede estar vacío.")

    resultado = generar_respuesta(mensaje, str(ruta_imagen) if ruta_imagen else None)

    data = {
        "component": "text",
        "intent": resultado.intencion,
        "confidence": resultado.puntaje,
        "entities": resultado.entidades,
        "response": resultado.respuesta,
    }

    if ruta_imagen is not None:
        clase, confianza = predecir_imagen(ruta_imagen)
        data.update(
            {
                "component": "vision",
                "intent": "clasificar_imagen",
                "class": clase,
                "label": _nombre_clase_visual(clase),
                "confidence": confianza,
                "response": (
                    f"La imagen parece corresponder a: "
                    f"{_nombre_clase_visual(clase)} "
                    f"(confianza {confianza:.1%}). Es una clasificación "
                    "educativa y no sustituye la evaluación de un especialista."
                ),
                "notice": (
                    "Clasificación educativa. No sustituye la evaluación "
                    "de un paleontólogo."
                ),
            }
        )

    return data


def clasificar_imagen(ruta_imagen: str | Path) -> dict:
    clase, confianza = predecir_imagen(ruta_imagen)
    return {
        "component": "vision",
        "intent": "clasificar_imagen",
        "class": clase,
        "label": _nombre_clase_visual(clase),
        "confidence": confianza,
        "response": (
            f"La imagen parece corresponder a: {_nombre_clase_visual(clase)} "
            f"(confianza {confianza:.1%}). Es una clasificación educativa "
            "y no sustituye la evaluación de un especialista."
        ),
        "notice": (
            "Clasificación educativa. No sustituye la evaluación "
            "de un paleontólogo."
        ),
    }
