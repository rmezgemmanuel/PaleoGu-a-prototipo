from __future__ import annotations

import os

import requests
import streamlit as st


API_BASE_URL = os.environ.get(
    "PALEOGUIA_API_URL",
    "http://127.0.0.1:5000",
).rstrip("/")
REQUEST_TIMEOUT = 120
MAX_IMAGE_SIZE = 10 * 1024 * 1024
ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png", "webp"]


st.set_page_config(
    page_title="PaleoGuía | Asistente paleontológico",
    page_icon="🦴",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 92% 8%, rgba(70, 87, 71, .16), transparent 34rem),
            #E5E1D5;
        color: #303C38;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #303C38;
        border-right: 1px solid #465747;
    }
    [data-testid="stSidebar"] * {
        color: #E5E1D5 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #78816B;
        opacity: .65;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] {
        background: #465747;
        border: 1px solid #78816B;
    }
    [data-testid="stSidebar"] [data-testid="stAlert"] * {
        color: #E5E1D5 !important;
    }
    [data-testid="stNotification"],
    [data-testid="stNotification"] *,
    [data-testid="stAlertContainer"],
    [data-testid="stAlertContainer"] * {
        color: #303C38 !important;
        opacity: 1 !important;
    }
    .paleoguia-status,
    .paleoguia-info,
    .paleoguia-warning,
    .paleoguia-error,
    .paleoguia-success {
        box-sizing: border-box;
        width: 100%;
        border-radius: .75rem;
        margin: .25rem 0 1rem;
        padding: .85rem 1rem;
        line-height: 1.45;
        font-weight: 500;
    }
    .paleoguia-status,
    .paleoguia-success {
        color: #F5F4F0;
        background: #465747;
        border: 1px solid #78816B;
    }
    .paleoguia-info {
        color: #303C38;
        background: #B7B6A1;
        border: 1px solid #78816B;
        min-height: 6rem;
    }
    .paleoguia-warning {
        color: #303C38;
        background: #B7B6A1;
        border: 1px solid #78816B;
    }
    .paleoguia-error {
        color: #F5F4F0;
        background: #303C38;
        border: 1px solid #465747;
    }
    .block-container {
        max-width: 1180px;
        padding-top: 1.6rem;
        color: #303C38;
    }
    .brand {
        color: #303C38 !important;
        font-weight: 800;
        letter-spacing: -.04em;
    }
    .hero {
        padding: 1.4rem 1.7rem;
        margin: .5rem 0 1.5rem;
        border: 1px solid #78816B;
        border-radius: 1.25rem;
        background: linear-gradient(120deg, #F5F4F0, #B7B6A1);
        box-shadow: 0 12px 32px rgba(48, 60, 56, .08);
    }
    .hero-kicker {
        color: #465747;
        font-size: .75rem;
        font-weight: 800;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .hero p { color: #303C38 !important; }
    h1, h2, h3, h4, h5, h6,
    p, span, label, caption, small {
        color: #303C38;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stMarkdownContainer"] [data-testid="stCaptionContainer"] {
        color: #465747 !important;
        opacity: 1;
    }
    [data-testid="stMarkdownContainer"] p {
        color: #303C38;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] caption,
    [data-testid="stSidebar"] small {
        color: #E5E1D5 !important;
    }
    div[data-testid="stChatMessage"] {
        border: 1px solid #B7B6A1;
        border-radius: 1rem;
        background: #F5F4F0;
        box-shadow: 0 6px 18px rgba(48, 60, 56, .06);
    }
    [data-testid="stChatInput"] {
        background: #F5F4F0;
        border: 1px solid #78816B;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextInput"] input {
        color: #303C38 !important;
        background: #F5F4F0 !important;
        border-color: #78816B !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stChatInput"] textarea::placeholder {
        color: #78816B !important;
    }
    .stButton > button,
    .stFormSubmitButton > button {
        color: #F5F4F0 !important;
        background: #465747 !important;
        border: 1px solid #465747 !important;
        border-radius: .65rem;
        font-weight: 700;
    }
    .stButton > button *,
    .stFormSubmitButton > button * {
        color: #F5F4F0 !important;
        opacity: 1 !important;
    }
    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        color: #303C38 !important;
        background: #B7B6A1 !important;
        border-color: #465747 !important;
    }
    .stButton > button:disabled,
    .stFormSubmitButton > button:disabled {
        color: #303C38 !important;
        background: #B7B6A1 !important;
        border: 1px solid #78816B !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploader"] {
        background: #F5F4F0;
        border: 1px dashed #78816B;
        border-radius: .8rem;
        margin-top: .25rem;
        margin-bottom: .75rem;
    }
    [data-testid="stFileUploader"] * {
        color: #303C38 !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #F5F4F0 !important;
        border: 1px dashed #78816B !important;
        color: #303C38 !important;
    }
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] span,
    [data-testid="stFileUploaderDropzone"] label {
        color: #465747 !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploader"] [role="button"],
    [data-testid="stFileUploader"] button {
        color: #F5F4F0 !important;
        background: #465747 !important;
        border: 1px solid #465747 !important;
    }
    [data-testid="stFileUploader"] [role="button"] *,
    [data-testid="stFileUploader"] button * {
        color: #F5F4F0 !important;
        opacity: 1 !important;
    }
    [data-testid="stFileUploader"] label {
        display: block;
        margin-bottom: .5rem;
        color: #303C38 !important;
        font-weight: 600;
    }
    [data-baseweb="notification"] {
        border-radius: .75rem;
    }
    div[data-testid="stAlert"] {
        color: #303C38;
    }
    div[data-testid="stAlert"][kind="info"] {
        background: #78816B;
        border: 1px solid #465747;
    }
    div[data-testid="stAlert"][kind="success"] {
        background: #465747;
        border: 1px solid #303C38;
    }
    div[data-testid="stAlert"][kind="warning"] {
        background: #B7B6A1;
        border: 1px solid #78816B;
    }
    div[data-testid="stAlert"][kind="error"] {
        background: #303C38;
        border: 1px solid #465747;
    }
    div[data-testid="stAlert"] *,
    div[data-testid="stAlert"][kind="success"] *,
    div[data-testid="stAlert"][kind="error"] * {
        color: #F5F4F0 !important;
    }
    div[data-testid="stAlert"][kind="info"] *,
    div[data-testid="stAlert"][kind="warning"] * {
        color: #303C38 !important;
    }
    [data-testid="stSpinner"] {
        color: #465747;
    }
    [data-testid="stProgress"] > div > div {
        background: #465747;
    }
    [data-testid="stCaptionContainer"] {
        color: #465747;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #78816B;
        border-radius: .75rem;
        background: #F5F4F0;
    }
    [data-testid="stExpander"] {
        border: 1px solid #78816B;
        background: #F5F4F0;
        border-radius: .75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str) -> dict:
    response = requests.get(
        f"{API_BASE_URL}{path}",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs) -> dict:
    response = requests.post(
        f"{API_BASE_URL}{path}",
        timeout=REQUEST_TIMEOUT,
        **kwargs,
    )
    try:
        data = response.json()
    except requests.exceptions.JSONDecodeError:
        response.raise_for_status()
        raise
    if not response.ok:
        raise RuntimeError(data.get("error", "La API rechazó la solicitud."))
    return data


with st.sidebar:
    st.markdown("## PaleoGuía")
    st.caption("Asistente educativo de paleontología")
    st.divider()
    try:
        system_status = api_get("/api/status")
        st.markdown(
            '<div class="paleoguia-status">API disponible</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Modelo visual listo"
            if system_status.get("visual_model_ready")
            else "Modelo visual no disponible"
        )
        monitoring = system_status.get("monitoring", {})
        st.caption(
            f"Solicitudes registradas: {monitoring.get('total_requests', 0)}"
        )
        if monitoring.get("total_requests", 0):
            st.caption(
                f"Éxito: {monitoring.get('success_rate', 0.0):.1%}"
            )
    except (requests.exceptions.RequestException, ValueError):
        st.markdown(
            '<div class="paleoguia-error">No se pudo conectar con la API Flask.</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"API configurada: {API_BASE_URL}")
    st.divider()
    st.caption(
        "Las respuestas y clasificaciones son orientativas; "
        "no sustituyen la evaluación de un especialista."
    )


st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker">Un viaje al pasado de la vida</div>
      <h1 class="brand">Descubre las historias que guardan los fósiles.</h1>
      <p>Aprende sobre paleontología y explora una clasificación visual experimental.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "¡Hola! Soy PaleoGuía. Pregúntame sobre fósiles, dinosaurios, "
                "eras geológicas o conservación."
            ),
        }
    ]

chat_column, vision_column = st.columns([1.1, 0.9], gap="large")

with chat_column:
    st.subheader("Conversemos")
    st.caption("Asistente paleontológico · Respuestas en español")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if "confidence" in message:
                st.caption(
                    f"Confianza de intención: {message['confidence']:.1%}"
                )

    with st.form("chat_form", clear_on_submit=True):
        prompt = st.text_input(
            "Tu pregunta",
            placeholder="Ej. ¿Cómo se forma un fósil?",
            max_chars=500,
            label_visibility="collapsed",
        )
        send_message = st.form_submit_button(
            "Enviar",
            type="primary",
            use_container_width=True,
        )

    if send_message:
        prompt = prompt.strip()
        if not prompt:
            st.markdown(
                '<div class="paleoguia-warning">Escribe una pregunta antes de enviar.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.session_state.messages.append(
                {"role": "user", "content": prompt}
            )
            try:
                answer = api_post(
                    "/api/chat",
                    json={"message": prompt},
                )
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer["response"],
                        "confidence": answer["confidence"],
                    }
                )
            except (
                requests.exceptions.RequestException,
                RuntimeError,
                KeyError,
                ValueError,
            ) as error:
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": f"No se pudo completar la consulta: {error}",
                    }
                )
            st.rerun()

with vision_column:
    st.subheader("Identifica un fósil")
    st.caption("Visión artificial · Amonites, trilobites y gasterópodos")
    st.markdown(
        '<div class="paleoguia-info">'
        "<strong>Modelo de visión artificial.</strong> Se entrenó con 69 imágenes "
        "de amonites, trilobites y gasterópodos fósiles. Por el tamaño limitado "
        "del conjunto, algunas predicciones pueden ser imprecisas."
        "</div>",
        unsafe_allow_html=True,
    )

    uploaded_image = st.file_uploader(
        "Selecciona una imagen",
        type=ALLOWED_IMAGE_TYPES,
        help="Formatos JPG, PNG o WEBP. Máximo 10 MB.",
    )

    if uploaded_image is not None:
        image_bytes = uploaded_image.getvalue()
        st.image(image_bytes, caption=uploaded_image.name, use_container_width=True)

        if len(image_bytes) > MAX_IMAGE_SIZE:
            st.markdown(
                '<div class="paleoguia-error">La imagen debe pesar menos de 10 MB.</div>',
                unsafe_allow_html=True,
            )
        elif st.button(
            "Analizar imagen",
            type="primary",
            use_container_width=True,
        ):
            try:
                with st.spinner("Analizando la imagen..."):
                    result = api_post(
                        "/api/classify-image",
                        files={
                            "image": (
                                uploaded_image.name,
                                image_bytes,
                                uploaded_image.type or "application/octet-stream",
                            )
                        },
                    )
                st.markdown(
                    '<div class="paleoguia-success">'
                    f"<strong>Resultado estimado:</strong> {result['label']} "
                    f"({result['confidence']:.1%} de confianza)"
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.caption(result["notice"])
            except (
                requests.exceptions.RequestException,
                RuntimeError,
                KeyError,
                ValueError,
            ) as error:
                st.markdown(
                    '<div class="paleoguia-error">'
                    f"No se pudo clasificar la imagen: {error}"
                    "</div>",
                    unsafe_allow_html=True,
                )

    st.markdown(
        '<div class="paleoguia-warning">'
        "<strong>Advertencia:</strong> la predicción es orientativa; no confirma "
        "autenticidad ni sustituye la evaluación de un especialista."
        "</div>",
        unsafe_allow_html=True,
    )
