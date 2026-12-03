from __future__ import annotations

import hashlib
import html
import json
import time
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional

import requests
from PIL import Image, UnidentifiedImageError


DATASET_DIR = Path(__file__).parent / "data" / "fossils"
MANIFEST_PATH = DATASET_DIR / "attribution.json"
API_URL = "https://commons.wikimedia.org/w/api.php"
IMAGES_PER_CLASS = 40
MAX_SEARCH_RESULTS = 100
THUMBNAIL_WIDTH = 256
USER_AGENT = (
    "PaleoGuiaAcademicProject/1.0 "
    "(educational fossil image classification)"
)
CLASS_QUERIES = {
    "ammonites": "ammonite fossil",
    "trilobites": "trilobite fossil",
    "fossil_fish": "fossil fish",
    "fossil_leaves": "fossil leaf",
    "fossil_gastropods": "fossil gastropod",
}


class TextoPlano(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: List[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def texto_metadata(value: str) -> str:
    parser = TextoPlano()
    parser.feed(html.unescape(value))
    return " ".join(" ".join(parser.parts).split())


def licencia_permitida(name: str) -> bool:
    return (
        name == "Public domain"
        or name.startswith("CC0")
        or name.startswith("PD ")
        or name.startswith("CC BY ")
        or name.startswith("CC BY-SA ")
    )


def buscar_imagenes(session: requests.Session, query: str) -> List[dict]:
    response = session.get(
        API_URL,
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrnamespace": 6,
            "gsrlimit": MAX_SEARCH_RESULTS,
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|sha1",
            "iiurlwidth": THUMBNAIL_WIDTH,
            "format": "json",
            "formatversion": 2,
        },
        timeout=(10, 30),
    )
    response.raise_for_status()
    return response.json().get("query", {}).get("pages", [])


def descargar_archivo(session: requests.Session, image_url: str) -> bytes:
    last_response: Optional[requests.Response] = None
    for attempt in range(5):
        response = session.get(image_url, timeout=(10, 30))
        if response.status_code == 429:
            last_response = response
            retry_after = response.headers.get("Retry-After")
            delay = (
                int(retry_after)
                if retry_after and retry_after.isdigit()
                else 10 * (attempt + 1)
            )
            time.sleep(delay)
            continue
        response.raise_for_status()
        time.sleep(2.0)
        return response.content
    raise requests.HTTPError(
        "Commons mantuvo el límite de solicitudes (HTTP 429).",
        response=last_response,
    )


def guardar_manifest(manifest: List[Dict[str, str]]) -> None:
    temporary_path = MANIFEST_PATH.with_suffix(".tmp")
    temporary_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(MANIFEST_PATH)


def descargar_dataset() -> None:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.exists():
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    else:
        existing_images = list(DATASET_DIR.glob("*/*.jpg"))
        if existing_images:
            raise FileExistsError(
                f"Hay imágenes sin manifiesto de atribución en {DATASET_DIR}. "
                "No se sobrescribieron."
            )
        manifest = []
        guardar_manifest(manifest)

    for record in manifest:
        if not (DATASET_DIR / record["file"]).is_file():
            raise FileNotFoundError(
                f"Falta una imagen del manifiesto: {record['file']}"
            )
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    sha1_descargados = {
        digest
        for record in manifest
        for digest in (record.get("sha1"), record.get("image_sha256"))
        if digest
    }

    for clase, query in CLASS_QUERIES.items():
        clase_dir = DATASET_DIR / clase
        clase_dir.mkdir(parents=True, exist_ok=True)
        descargadas = sum(record["class"] == clase for record in manifest)
        if descargadas >= IMAGES_PER_CLASS:
            continue
        try:
            paginas = buscar_imagenes(session, query)
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code == 429:
                raise RuntimeError(
                    "Wikimedia Commons limitó la búsqueda. "
                    "Vuelve a ejecutar el script más tarde para continuar."
                ) from error
            raise

        for pagina in paginas:
            if descargadas >= IMAGES_PER_CLASS:
                break

            info = pagina.get("imageinfo", [{}])[0]
            metadata = info.get("extmetadata", {})
            license_name = texto_metadata(
                metadata.get("LicenseShortName", {}).get("value", "")
            )
            sha1 = info.get("sha1", "")
            image_url = info.get("thumburl")
            if (
                not image_url
                or not sha1
                or sha1 in sha1_descargados
                or not licencia_permitida(license_name)
            ):
                continue

            try:
                image_bytes = descargar_archivo(session, image_url)
                with Image.open(BytesIO(image_bytes)) as source:
                    source.verify()
                with Image.open(BytesIO(image_bytes)) as source:
                    image = source.convert("RGB")
                    if min(image.size) < 64:
                        continue
                    image_hash = hashlib.sha256(image_bytes).hexdigest()
                    if image_hash in sha1_descargados:
                        continue
                    image_path = clase_dir / f"{descargadas + 1:04d}.jpg"
                    image.save(image_path, format="JPEG", quality=92)
            except requests.HTTPError as error:
                if error.response is not None and error.response.status_code == 429:
                    raise RuntimeError(
                        "Wikimedia Commons limitó las descargas. "
                        "Las imágenes y atribuciones ya obtenidas se guardaron; "
                        "vuelve a ejecutar el script más tarde para continuar."
                    ) from error
                print(
                    "No se pudo descargar "
                    f"{ascii(pagina.get('title', 'imagen'))}: {error}"
                )
                continue
            except (
                requests.RequestException,
                OSError,
                UnidentifiedImageError,
            ) as error:
                safe_title = ascii(pagina.get("title", "imagen"))
                print(f"No se pudo descargar {safe_title}: {error}")
                continue

            sha1_descargados.add(sha1)
            sha1_descargados.add(image_hash)
            manifest.append({
                "class": clase,
                "file": str(image_path.relative_to(DATASET_DIR)),
                "title": pagina.get("title", ""),
                "author": texto_metadata(
                    metadata.get("Artist", {}).get("value", "")
                ),
                "credit": texto_metadata(
                    metadata.get("Credit", {}).get("value", "")
                ),
                "license": license_name,
                "license_url": metadata.get("LicenseUrl", {}).get(
                    "value", ""
                ),
                "source_page": info.get("descriptionurl", ""),
                "sha1": sha1,
                "image_sha256": image_hash,
            })
            guardar_manifest(manifest)
            descargadas += 1
            print(f"{clase}: {descargadas}/{IMAGES_PER_CLASS}")

        if descargadas < 20:
            raise RuntimeError(
                f"Solo se obtuvieron {descargadas} imágenes licenciadas "
                f"para {clase}; se requieren al menos 20."
            )

    print(f"Dataset listo: {len(manifest)} imágenes en {DATASET_DIR}")
    print(f"Atribuciones y licencias: {MANIFEST_PATH}")


if __name__ == "__main__":
    descargar_dataset()
