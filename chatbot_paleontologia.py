
from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Tuple

from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer


tokenizer = RegexpTokenizer(r"\w+")
stemmer = SnowballStemmer("spanish")


INTENCIONES: Dict[str, Dict[str, List[str]]] = {
    "saludo": {
        "ejemplos": ["hola", "buenos dias", "buenas tardes", "que tal"],
        "respuestas": [
            "Hola, soy PaleoGuía. Puedo ayudarte con fósiles, dinosaurios, eras geológicas y conservación.",
        ],
    },
    "que_es_paleontologia": {
        "ejemplos": [
            "que es la paleontologia",
            "que estudia la paleontologia",
            "para que sirve la paleontologia",
        ],
        "respuestas": [
            "La paleontología estudia la vida del pasado mediante fósiles, huellas y otras evidencias preservadas en las rocas.",
        ],
    },
    "que_es_fosil": {
        "ejemplos": ["que es un fosil", "define fosil", "que significa fosil"],
        "respuestas": [
            "Un fósil es un resto, huella o evidencia de un organismo del pasado que se conservó en materiales geológicos.",
        ],
    },
    "fosilizacion": {
        "ejemplos": [
            "como se forman los fosiles",
            "como ocurre la fosilizacion",
            "como se conserva un organismo",
        ],
        "respuestas": [
            "La fosilización puede ocurrir cuando los restos quedan enterrados y, durante largos periodos, son preservados o reemplazados por minerales.",
        ],
    },
    "eras_geologicas": {
        "ejemplos": [
            "cuales son las eras geologicas",
            "que eras existen",
            "como se divide el tiempo geologico",
        ],
        "respuestas": [
            "Las principales eras que estudiaremos son Paleozoico, Mesozoico y Cenozoico; cada una representa una etapa de la historia de la vida.",
        ],
    },
    "dinosaurios": {
        "ejemplos": [
            "cuando vivieron los dinosaurios",
            "en que era vivieron los dinosaurios",
            "quiero saber sobre dinosaurios",
        ],
        "respuestas": [
            "Los dinosaurios vivieron principalmente durante el Mesozoico, que incluye los periodos Triásico, Jurásico y Cretácico.",
        ],
    },
    "dinosaurio_vs_reptil": {
        "ejemplos": [
            "todos los animales prehistoricos eran dinosaurios",
            "un pterosaurio era dinosaurio",
            "diferencia entre dinosaurio y reptil marino",
        ],
        "respuestas": [
            "No. Los dinosaurios fueron un grupo específico. También existieron pterosaurios, reptiles marinos y otros organismos que no eran dinosaurios.",
        ],
    },
    "hallazgo_fosil": {
        "ejemplos": [
            "encontre un fosil",
            "que hago si encuentro un fosil",
            "encontre una piedra que parece fosil",
        ],
        "respuestas": [
            "No lo golpees, limpies ni vendas. Registra el lugar del hallazgo y consulta a un museo, universidad o autoridad paleontológica.",
        ],
    },
    "conservacion": {
        "ejemplos": [
            "por que debemos cuidar los fosiles",
            "como conservar un fosil",
            "por que es importante proteger el patrimonio fosil",
        ],
        "respuestas": [
            "Los fósiles son patrimonio científico y cultural. Conservarlos permite estudiar la historia de la vida y del planeta.",
        ],
    },
    "museos": {
        "ejemplos": [
            "donde puedo aprender mas",
            "que museo puedo visitar",
            "donde estudiar paleontologia",
        ],
        "respuestas": [
            "Puedes consultar museos, universidades, colecciones científicas y publicaciones de instituciones paleontológicas reconocidas.",
        ],
    },
    "despedida": {
        "ejemplos": [
            "gracias",
            "gracias por la informacion",
            "adios",
            "hasta luego",
            "eso es todo",
        ],
        "respuestas": [
            "Gracias por conversar conmigo. Continúa explorando el fascinante mundo de la paleontología.",
        ],
    },
}


PALABRAS_VACIAS = {
    "a", "al", "con", "cual", "de", "el", "en", "es", "la",
    "las", "los", "me", "que", "se", "un", "una", "y",
}


ENTIDADES = {
    "fósil": {"fosil", "fósil", "fósiles", "fosiles"},
    "dinosaurio": {"dinosaurio", "dinosaurios"},
    "paleontología": {"paleontologia", "paleontologías"},
    "conservación": {"conservacion", "conservación", "patrimonio"},
    "museo": {"museo", "museos", "universidad", "universidades"},
}


@dataclass(frozen=True)
class Resultado:
    intencion: str
    puntaje: int
    entidades: Dict[str, str]
    respuesta: str


def normalizar_texto(texto: str) -> str:
    texto = texto.lower()
    texto = unicodedata.normalize("NFD", texto)
    texto = "".join(
        caracter for caracter in texto
        if unicodedata.category(caracter) != "Mn"
    )
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar_y_stem(texto: str) -> Tuple[List[str], List[str]]:
    tokens = tokenizer.tokenize(normalizar_texto(texto))
    tokens_utiles = [
        token for token in tokens
        if token not in PALABRAS_VACIAS
    ]
    return tokens_utiles, [
        stemmer.stem(token) for token in tokens_utiles
    ]


def construir_vocabularios() -> Dict[str, set[str]]:
    return {
        intencion: {
            stem
            for ejemplo in datos["ejemplos"]
            for stem in tokenizar_y_stem(ejemplo)[1]
        }
        for intencion, datos in INTENCIONES.items()
    }


VOCABULARIOS = construir_vocabularios()


def detectar_entidades(mensaje: str) -> Dict[str, str]:
    tokens = set(tokenizer.tokenize(normalizar_texto(mensaje)))
    encontradas = [
        nombre
        for nombre, palabras in ENTIDADES.items()
        if tokens.intersection(
            normalizar_texto(palabra) for palabra in palabras
        )
    ]
    return {
        "tema": ", ".join(encontradas)
        if encontradas else "no especificado"
    }


def detectar_intencion(mensaje: str) -> Tuple[str, int]:
    _, stems = tokenizar_y_stem(mensaje)
    stems_mensaje = set(stems)

    puntajes = {
        intencion: len(stems_mensaje.intersection(vocabulario))
        for intencion, vocabulario in VOCABULARIOS.items()
    }

    mejor_intencion, mejor_puntaje = max(
        puntajes.items(),
        key=lambda item: item[1]
    )

    if mejor_puntaje == 0:
        return "desconocida", mejor_puntaje

    return mejor_intencion, mejor_puntaje


def generar_respuesta(mensaje: str) -> Resultado:
    intencion, puntaje = detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)

    if intencion == "desconocida":
        respuesta = (
            "No estoy seguro de haber entendido. Puedo ayudarte con "
            "paleontología, fósiles, dinosaurios, eras geológicas y conservación."
        )
    else:
        respuesta = random.choice(INTENCIONES[intencion]["respuestas"])

    return Resultado(intencion, puntaje, entidades, respuesta)


def iniciar_chatbot() -> None:
    print("PaleoGuía: Hola. Escribe 'salir' para terminar.")

    while True:
        mensaje = input("Usuario: ").strip()

        if normalizar_texto(mensaje) == "salir":
            print("PaleoGuía: Hasta pronto.")
            break

        resultado = generar_respuesta(mensaje)
        print(f"PaleoGuía: {resultado.respuesta}\n")


if __name__ == "__main__":
    iniciar_chatbot()
