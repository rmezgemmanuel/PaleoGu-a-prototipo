
from __future__ import annotations

import argparse
import random
import re
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


tokenizer = RegexpTokenizer(r"[a-z0-9]+")
stemmer = SnowballStemmer("spanish")


INTENCIONES: Dict[str, Dict[str, List[str]]] = {
    "saludo": {
        "ejemplos": [
            "hola",
            "buenos dias",
            "buenas tardes",
            "que tal",
            "hola paleoguia como estas",
            "buenas noches",
        ],
        "respuestas": [
            "Hola, soy PaleoGuía. Puedo ayudarte con fósiles, dinosaurios, eras geológicas y conservación.",
        ],
    },
    "que_es_paleontologia": {
        "ejemplos": [
            "que es la paleontologia",
            "que estudia la paleontologia",
            "para que sirve la paleontologia",
            "puedes explicarme que es la paleontologia",
            "explica que es la paleontologia",
            "de que trata la paleontologia",
        ],
        "respuestas": [
            "La paleontología estudia la vida del pasado mediante fósiles, huellas y otras evidencias preservadas en las rocas.",
        ],
    },
    "que_es_fosil": {
        "ejemplos": [
            "que es un fosil",
            "define fosil",
            "que significa fosil",
            "dime lo que es un fosil",
            "puedes explicarme que es un fosil",
            "a que llamamos fosil",
        ],
        "respuestas": [
            "Un fósil es un resto, huella o evidencia de un organismo del pasado que se conservó en materiales geológicos.",
        ],
    },
    "fosilizacion": {
        "ejemplos": [
            "como se forman los fosiles",
            "como ocurre la fosilizacion",
            "como se conserva un organismo",
            "como se crea un fosil",
            "como hago un fosil",
            "explica el proceso de formacion de un fosil",
            "cual es el proceso de fosilizacion",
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
            "explica las eras geologicas",
            "que es el mesozoico y el paleozoico",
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
            "en que epoca vivieron los dinosaurios",
            "cuentame sobre los dinosaurios",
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
            "los mosasaurios o plesiosaurios son dinosaurios",
            "un mamut es un dinosaurio",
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
            "encontre un fosil que debo hacer",
            "halle algo que parece hueso fosilizado",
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
            "por que hay que proteger los fosiles",
            "cual es el valor de conservar fosiles",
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
            "donde puedo ver fosiles y colecciones",
            "recomiendame museos o recursos de paleontologia",
        ],
        "respuestas": [
            "Puedes consultar museos, universidades, colecciones científicas y publicaciones de instituciones paleontológicas reconocidas.",
        ],
    },
    "clasificar_imagen": {
        "ejemplos": [
            "puedes analizar esta imagen",
            "que se ve en esta foto",
            "clasifica esta imagen de fosil",
            "identifica que tipo de ejemplar es en la imagen",
            "revisa esta foto por favor",
        ],
        "respuestas": [
            "Por ahora solo puedo conversar por texto y no puedo analizar imágenes. Puedes describir el ejemplar para que intente orientarte.",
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


STOPWORDS_ES = set(stopwords.words("spanish"))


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
    puntaje: float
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
        if token not in STOPWORDS_ES
    ]
    return tokens_utiles, [
        stemmer.stem(token) for token in tokens_utiles
    ]


def preprocesar_texto(texto: str) -> str:
    _, stems = tokenizar_y_stem(texto)
    return " ".join(stems)


def obtener_datos_entrenamiento() -> Tuple[List[str], List[str]]:
    textos = []
    etiquetas = []
    for intencion, datos in INTENCIONES.items():
        textos.extend(datos["ejemplos"])
        etiquetas.extend([intencion] * len(datos["ejemplos"]))
    return textos, etiquetas


def crear_clasificador_texto() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=preprocesar_texto,
                    tokenizer=str.split,
                    token_pattern=None,
                    lowercase=False,
                    ngram_range=(1, 2),
                ),
            ),
            ("clasificador", MultinomialNB(alpha=0.05)),
        ]
    )


def evaluar_clasificador_texto() -> Dict[str, object]:
    textos, etiquetas = obtener_datos_entrenamiento()
    clasificador = crear_clasificador_texto()
    validacion = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    predicciones = cross_val_predict(
        clasificador,
        textos,
        etiquetas,
        cv=validacion,
    )
    nombres = sorted(set(etiquetas))
    return {
        "accuracy": accuracy_score(etiquetas, predicciones),
        "precision_macro": precision_score(
            etiquetas, predicciones, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            etiquetas, predicciones, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            etiquetas, predicciones, average="macro", zero_division=0
        ),
        "clases": nombres,
        "matriz_confusion": confusion_matrix(
            etiquetas, predicciones, labels=nombres
        ).tolist(),
        "reporte": classification_report(
            etiquetas, predicciones, labels=nombres, zero_division=0
        ),
    }


TEXTOS_ENTRENAMIENTO, ETIQUETAS_ENTRENAMIENTO = obtener_datos_entrenamiento()
CLASIFICADOR_TEXTO = crear_clasificador_texto().fit(
    TEXTOS_ENTRENAMIENTO,
    ETIQUETAS_ENTRENAMIENTO,
)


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


def detectar_intencion(mensaje: str) -> Tuple[str, float]:
    vectorizador = CLASIFICADOR_TEXTO.named_steps["tfidf"]
    if vectorizador.transform([mensaje]).nnz == 0:
        return "desconocida", 0.0

    probabilidades = CLASIFICADOR_TEXTO.predict_proba([mensaje])[0]
    indice = probabilidades.argmax()
    return (
        str(CLASIFICADOR_TEXTO.classes_[indice]),
        float(probabilidades[indice]),
    )


def generar_respuesta(
    mensaje: str,
    ruta_imagen: Optional[str] = None,
) -> Resultado:
    intencion, puntaje = detectar_intencion(mensaje)
    entidades = detectar_entidades(mensaje)

    if intencion == "clasificar_imagen" and ruta_imagen is None:
        respuesta = (
            "Para analizar una imagen, proporciona la ruta local del archivo "
            "cuando te la solicite."
        )
    elif intencion == "clasificar_imagen":
        from modelo_visual import predecir_imagen

        clase, confianza = predecir_imagen(ruta_imagen)
        nombre_clase = {
            "ammonites": "amonite",
            "trilobites": "trilobite",
            "fossil_fish": "pez fósil",
            "fossil_leaves": "hoja fósil",
            "fossil_gastropods": "gasterópodo fósil",
        }.get(clase, clase.replace("_", " "))
        respuesta = (
            f"La imagen parece corresponder a: {nombre_clase} "
            f"(confianza {confianza:.1%}). Es una clasificación educativa "
            "y no sustituye la evaluación de un especialista."
        )
        puntaje = confianza
    elif intencion == "desconocida":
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

        ruta_imagen = None
        if detectar_intencion(mensaje)[0] == "clasificar_imagen":
            ruta_imagen = input(
                "PaleoGuía: Escribe la ruta de la imagen o presiona Enter para omitirla: "
            ).strip() or None

        try:
            resultado = generar_respuesta(mensaje, ruta_imagen)
        except FileNotFoundError as error:
            print(f"PaleoGuía: {error}\n")
            continue
        print(f"PaleoGuía: {resultado.respuesta}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chatbot educativo PaleoGuía")
    parser.add_argument(
        "--evaluar-texto",
        action="store_true",
        help="Evalúa la clasificación de intenciones con validación cruzada",
    )
    argumentos = parser.parse_args()
    if argumentos.evaluar_texto:
        resultados = evaluar_clasificador_texto()
        print(f"Accuracy: {resultados['accuracy']:.4f}")
        print(f"Precision macro: {resultados['precision_macro']:.4f}")
        print(f"Recall macro: {resultados['recall_macro']:.4f}")
        print(f"F1 macro: {resultados['f1_macro']:.4f}")
        print("Reporte por intención:")
        print(resultados["reporte"])
        print("Orden de clases para la matriz:")
        print(resultados["clases"])
        print("Matriz de confusión:")
        for fila in resultados["matriz_confusion"]:
            print(fila)
    else:
        iniciar_chatbot()
