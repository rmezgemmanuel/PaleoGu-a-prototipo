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

## Dataset visual

El preparador consulta Wikimedia Commons para crear cinco clases: ammonites,
trilobites, peces fósiles, hojas fósiles y gasterópodos fósiles. Solo descarga
imágenes cuya metadata indique dominio público/CC0, CC BY o CC BY-SA. Guarda
la atribución, licencia y página de origen de cada imagen en
`data/fossils/attribution.json`.

Las licencias pueden variar por imagen; revisa el manifiesto y respeta sus
condiciones al reutilizar los archivos. No redistribuyas el conjunto de
imágenes sin verificar las licencias individuales.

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

## Validaciones

```powershell
python -m unittest pruebas_funcionales.py
```
