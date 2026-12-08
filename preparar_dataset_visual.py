from __future__ import annotations

from pathlib import Path

from PIL import Image, UnidentifiedImageError


DATASET_DIR = Path(__file__).parent / "data" / "fossils"
CLASSES = ("ammonites", "trilobites", "fossil_gastropods")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_IMAGES_PER_CLASS = 10


def validar_dataset() -> dict[str, int]:
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"No existe el dataset local: {DATASET_DIR}")

    counts: dict[str, int] = {}
    for class_name in CLASSES:
        class_dir = DATASET_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Falta la carpeta de clase: {class_dir}")

        valid_images = 0
        for image_path in class_dir.iterdir():
            if (
                image_path.is_file()
                and image_path.suffix.lower() in SUPPORTED_EXTENSIONS
            ):
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    valid_images += 1
                except (OSError, UnidentifiedImageError):
                    print(f"Imagen inválida omitida: {image_path}")

        if valid_images < MIN_IMAGES_PER_CLASS:
            raise ValueError(
                f"La clase {class_name} tiene {valid_images} imágenes válidas; "
                f"se requieren al menos {MIN_IMAGES_PER_CLASS}."
            )
        counts[class_name] = valid_images

    return counts


if __name__ == "__main__":
    dataset_counts = validar_dataset()
    print(f"Dataset local válido: {DATASET_DIR}")
    for class_name, count in dataset_counts.items():
        print(f"{class_name}: {count} imágenes")
