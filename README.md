# PaleoGuía

Prototipo educativo multimodal para responder preguntas introductorias de
paleontología y ofrecer una clasificación visual orientativa de fósiles.
No sustituye la evaluación de un paleontólogo.

## Requisitos

Se recomienda Python 3.10 o superior. Instala las dependencias desde esta
carpeta:

```powershell
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords
```

La descarga de `stopwords` se realiza una sola vez por entorno de Python.

## Clasificador de intenciones

El chatbot representa los mensajes con TF-IDF (unigramas y bigramas) y predice
la intención con `MultinomialNB`. El preprocesamiento normaliza, elimina las
stopwords de NLTK y aplica stemming en español.

Evalúa el clasificador usando validación cruzada estratificada de cinco folds:

```powershell
python chatbot_paleontologia.py --evaluar-texto
```

El comando reporta accuracy, precisión, recall, F1 macro, reporte por clase y
matriz de confusión.

Con el conjunto actual de ejemplos, la validación cruzada estratificada de
cinco folds obtuvo:

- Accuracy: 66.15 %
- Precision macro: 69.29 %
- Recall macro: 66.07 %
- F1 macro: 64.81 %

## Dataset visual

El preparador valida localmente el dataset organizado en tres clases:
ammonites, trilobites y gasterópodos fósiles. Comprueba que existan las
carpetas, que haya suficientes imágenes y que cada archivo pueda abrirse
como imagen.

```powershell
python preparar_dataset_visual.py
```

Las imágenes quedan organizadas en carpetas por clase. El entrenamiento hace
una partición estratificada 70/15/15 para entrenamiento, validación y prueba.

## Modelo visual y uso

Entrena ResNet50 con pesos preentrenados de ImageNet y evalúa el conjunto de
prueba:

```powershell
python modelo_visual.py --epochs 5
```

Guarda los pesos en `models/resnet50_fossils.pth` y las métricas en
`models/resnet50_metrics.json`. Los pesos preentrenados se descargan la primera
vez; en CPU el entrenamiento puede tardar.

Inicia el chatbot:

```powershell
python chatbot_paleontologia.py
```

Para analizar una imagen, escribe una consulta como “clasifica esta imagen” y
proporciona su ruta local. La respuesta incluye la clase predicha y confianza,
con una advertencia de uso educativo.

La evaluación actual del modelo visual con 69 imágenes locales obtuvo:

- Accuracy de prueba: 72.73 %
- Precision macro: 70.00 %
- Recall macro: 69.44 %
- F1 macro: 68.89 %
- División: 48 entrenamiento, 10 validación y 11 prueba.

La matriz de confusión registrada está disponible en
`models/resnet50_metrics.json`. La clasificación visual es orientativa y
tiene margen de mejora; una clasificación realizada sobre una imagen de prueba
de amonites fue devuelta como gasterópodo fósil con 58.24 % de confianza.

## Validaciones

```powershell
python -m unittest pruebas_funcionales.py
python -m unittest pruebas_web.py
```

## Interfaz Streamlit y API REST Flask

La interfaz está implementada en `streamlit_app.py` y consume los endpoints
REST de Flask. Instala todas las dependencias desde la carpeta del proyecto:

```powershell
python -m pip install -r requirements.txt
```

Inicia Flask en una terminal:

```powershell
python app.py
```

Inicia Streamlit en otra terminal:

```powershell
python -m streamlit run streamlit_app.py
```

Abre `http://localhost:8501`. Por defecto, Streamlit se conecta al API en
`http://127.0.0.1:5000`. Se puede cambiar la dirección del API con la variable
de entorno `PALEOGUIA_API_URL`. El tema claro, la paleta de alto contraste y
el límite de carga de 10 MB están configurados en `.streamlit/config.toml`;
reinicia Streamlit después de modificar esa configuración.

La interfaz aplica la paleta `#E5E1D5`, `#B7B6A1`, `#78816B`, `#465747`
y `#303C38` a fondo, tarjetas, barra lateral, títulos, botones, mensajes,
alertas, campos, carga de imágenes y estados de operación.

Para iniciar ambos servicios con Docker Compose:

```powershell
docker compose up --build
```

La interfaz queda disponible en `http://localhost:8501`; el API Flask solo es
accesible entre los servicios del compose.

Endpoints disponibles:

- `GET /api/status`: estado de los modelos.
- `POST /api/chat`: recibe `{"message": "¿Qué es un fósil?"}`.
- `POST /api/classify-image`: recibe un archivo multipart llamado `image`.
- `GET /api/metrics`: resumen operativo de solicitudes, éxitos y errores.

## Agente y monitorización

`agente_paleoguia.py` coordina las respuestas textuales y visuales. El módulo
registra solo operación, intención, confianza, duración y errores; no guarda
mensajes completos ni imágenes.

`monitor_operacion.py` conserva eventos técnicos en `logs/operacion.jsonl`.
Streamlit y el endpoint `/api/status` muestran el estado y el resumen básico
de uso. El archivo conserva como máximo 10,000 eventos para evitar crecimiento
ilimitado.

## Despliegue local con Cloudflare

1. Inicia Streamlit y Flask, o ejecuta `docker compose up --build`.
2. Instala Cloudflare Tunnel y autentícate en tu cuenta.
3. Crea un túnel desde el panel o con `cloudflared tunnel create paleoguia`.
4. Enruta un hostname de tu dominio al servicio local Streamlit:
   `http://localhost:8501`.
5. Inicia el túnel con la configuración creada en Cloudflare.

No publiques un identificador de túnel, credenciales o archivos de configuración
privados dentro del repositorio.
