# PaleoGuía: prototipo de arquitectura conversacional

Prototipo de un chatbot educativo basado en reglas para responder preguntas
introductorias sobre paleontología. Fue diseñado para el proyecto académico
de inteligencia artificial y utiliza Python 3.10 o superior y NLTK.

## Arquitectura conceptual

```text
Usuario
  |
  v
Interfaz de consola
  |
  v
Normalización y tokenización (NLTK)
  |
  v
Detección de intención + entidades
  |
  +--> Base de conocimiento local (INTENCIONES)
  |
  v
Gestor del flujo conversacional
  |
  v
Respuesta al usuario
```

### Componentes

- **Usuario:** estudiante, docente, visitante de museo o público general.
- **Chatbot:** procesa el lenguaje, clasifica la intención y selecciona una respuesta.
- **Base de conocimiento:** diccionario local con ejemplos y respuestas sobre paleontología.
- **Flujo conversacional:** saludo, pregunta, detección, respuesta y despedida.
- **NLTK:** `RegexpTokenizer` para tokenización y `SnowballStemmer` para stemming en español.
- **Fallback:** respuesta segura para preguntas fuera del alcance.

## Instalación y ejecución

Desde esta carpeta:

```bash
py -3.10 -m pip install -r requirements.txt
py -3.10 chatbot_paleontologia.py
```

Para ejecutar las pruebas funcionales:

```bash
py -3.10 pruebas_funcionales.py
```

Las pruebas incluyen diecisiete conversaciones distintas y reportan la
precisión de clasificación. El proceso termina con código de error si algún
caso falla, para que pueda usarse en una validación automatizada. El prototipo
no identifica fósiles a partir de imágenes ni
confirma hallazgos científicos; ante un posible fósil recomienda consultar a
un museo, universidad o autoridad competente.

## Publicación en GitHub

El código puede subirse a un repositorio propio conservando esta estructura:

```text
Prototipo propio/
├── chatbot_paleontologia.py
├── pruebas_funcionales.py
├── requirements.txt
└── README.md
```

Antes de publicar, se recomienda agregar capturas de la ejecución en una
carpeta `evidencias/` y documentar el enlace al repositorio en el informe.
