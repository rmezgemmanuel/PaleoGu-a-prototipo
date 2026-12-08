from __future__ import annotations

import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from threading import Lock

from flask import Flask, jsonify, request
from PIL import UnidentifiedImageError
from werkzeug.utils import secure_filename

from agente_paleoguia import clasificar_imagen, procesar_mensaje_usuario
from modelo_visual import METRICS_PATH, MODEL_PATH
from monitor_operacion import leer_resumen, registrar_evento


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_SIZE = 10 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_SIZE

RATE_LIMIT_WINDOW_SECONDS = 60
RATE_LIMIT_CHAT = 30
RATE_LIMIT_IMAGE = 10
_rate_limit_lock = Lock()
_rate_limits = defaultdict(list)


def permitir_solicitud(operation: str) -> bool:
    client_ip = request.headers.get(
        "CF-Connecting-IP",
        request.remote_addr or "unknown",
    )
    key = (client_ip, operation)
    now = time.monotonic()

    with _rate_limit_lock:
        recent_requests = [
            timestamp
            for timestamp in _rate_limits[key]
            if now - timestamp < RATE_LIMIT_WINDOW_SECONDS
        ]
        limit = (
            RATE_LIMIT_CHAT
            if operation == "chat"
            else RATE_LIMIT_IMAGE
        )
        if len(recent_requests) >= limit:
            _rate_limits[key] = recent_requests
            return False
        recent_requests.append(now)
        _rate_limits[key] = recent_requests
    return True


def rechazar_por_limite(operation: str):
    return (
        jsonify(
            {
                "error": (
                    "Has enviado demasiadas solicitudes. "
                    "Espera un minuto antes de intentar nuevamente."
                )
            }
        ),
        429,
    )


@app.get("/")
def index():
    return jsonify(
        {
            "service": "PaleoGuía API",
            "interface": "http://localhost:8501",
            "status_endpoint": "/api/status",
        }
    )


@app.get("/api/status")
def status():
    text_ready = True
    visual_ready = MODEL_PATH.is_file() and METRICS_PATH.is_file()
    summary = leer_resumen()
    return jsonify(
        {
            "status": "ok",
            "text_model_ready": text_ready,
            "visual_model_ready": visual_ready,
            "monitoring": summary,
        }
    )


@app.get("/api/metrics")
def metrics():
    return jsonify(leer_resumen())


@app.post("/api/chat")
def chat():
    started = time.perf_counter()
    if not permitir_solicitud("chat"):
        registrar_evento(
            operation="chat",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="rate_limited",
        )
        return rechazar_por_limite("chat")
    data = request.get_json(silent=True) or request.form.to_dict()
    if not data or not isinstance(data.get("message"), str):
        registrar_evento(
            operation="chat",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="missing_message",
        )
        return jsonify({"error": "El campo 'message' es obligatorio."}), 400

    message = data["message"].strip()
    if not message:
        registrar_evento(
            operation="chat",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="empty_message",
        )
        return jsonify({"error": "El mensaje no puede estar vacío."}), 400

    try:
        result = procesar_mensaje_usuario(message)
    except (RuntimeError, ValueError, KeyError):
        registrar_evento(
            operation="chat",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="processing_error",
        )
        return jsonify({"error": "No fue posible procesar el mensaje."}), 422

    registrar_evento(
        operation="chat",
        status="success",
        duration_ms=(time.perf_counter() - started) * 1000,
        intent=result["intent"],
        confidence=result["confidence"],
    )
    return jsonify(
        {
            "intent": result["intent"],
            "confidence": result["confidence"],
            "entities": result["entities"],
            "response": result["response"],
            "coordinated_by": "PaleoGuiaAgent",
        }
    )


@app.post("/api/classify-image")
def classify_image():
    started = time.perf_counter()
    if not permitir_solicitud("classify_image"):
        registrar_evento(
            operation="classify_image",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="rate_limited",
        )
        return rechazar_por_limite("classify_image")
    uploaded = request.files.get("image")
    if uploaded is None or uploaded.filename == "":
        registrar_evento(
            operation="classify_image",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="missing_image",
        )
        return jsonify({"error": "Debes adjuntar una imagen."}), 400

    filename = secure_filename(uploaded.filename)
    extension = Path(filename).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        registrar_evento(
            operation="classify_image",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="unsupported_extension",
        )
        return jsonify(
            {"error": "Formato no compatible. Usa JPG, PNG o WEBP."}
        ), 400

    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False,
        ) as temporary_file:
            uploaded.save(temporary_file)
            temporary_path = Path(temporary_file.name)

        result = clasificar_imagen(temporary_path)
        registrar_evento(
            operation="classify_image",
            status="success",
            duration_ms=(time.perf_counter() - started) * 1000,
            intent=result["intent"],
            confidence=result["confidence"],
        )
        result["coordinated_by"] = "PaleoGuiaAgent"
        return jsonify(result)
    except FileNotFoundError as error:
        registrar_evento(
            operation="classify_image",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="model_or_image_not_found",
        )
        return jsonify({"error": str(error)}), 503
    except (OSError, UnidentifiedImageError, RuntimeError, ValueError, KeyError):
        app.logger.exception("No fue posible procesar la imagen adjunta")
        registrar_evento(
            operation="classify_image",
            status="error",
            duration_ms=(time.perf_counter() - started) * 1000,
            error="processing_error",
        )
        return jsonify(
            {"error": "No fue posible procesar la imagen adjunta."}
        ), 422
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify(
        {"error": "La imagen supera el límite permitido de 10 MB."}
    ), 413


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Ruta no encontrada."}), 404


@app.errorhandler(500)
def internal_error(_error):
    app.logger.exception("Error interno del servidor")
    return jsonify({"error": "Error interno del servidor."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    try:
        from waitress import serve
        serve(app, host="0.0.0.0", port=port)
    except ImportError:
        app.run(host="0.0.0.0", port=port)
