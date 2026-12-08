from __future__ import annotations

import argparse
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet50_Weights


BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "data" / "fossils"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "resnet50_fossils.pth"
METRICS_PATH = MODEL_DIR / "resnet50_metrics.json"
IMAGE_SIZE = 224
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def fijar_semillas(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def crear_transformaciones() -> Tuple[transforms.Compose, transforms.Compose]:
    entrenamiento = transforms.Compose(
        [
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.15,
                contrast=0.15,
                saturation=0.1,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    evaluacion = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ]
    )
    return entrenamiento, evaluacion


def crear_modelo(cantidad_clases: int, pretrained: bool = True) -> torch.nn.Module:
    pesos = ResNet50_Weights.DEFAULT if pretrained else None
    modelo = models.resnet50(weights=pesos)
    for parametro in modelo.parameters():
        parametro.requires_grad = False
    for parametro in modelo.layer4.parameters():
        parametro.requires_grad = True
    modelo.fc = nn.Linear(modelo.fc.in_features, cantidad_clases)
    return modelo


def particionar_indices(
    etiquetas: List[int],
) -> Tuple[List[int], List[int], List[int]]:
    indices = np.arange(len(etiquetas))
    train_idx, holdout_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=42,
        stratify=etiquetas,
    )
    val_idx, test_idx = train_test_split(
        holdout_idx,
        test_size=0.50,
        random_state=42,
        stratify=np.asarray(etiquetas)[holdout_idx],
    )
    return train_idx.tolist(), val_idx.tolist(), test_idx.tolist()


def entrenar_y_evaluar(
    epochs: int = 5,
    batch_size: int = 8,
    data_dir: Path = DATASET_DIR,
    pretrained: bool = True,
    output_dir: Path = MODEL_DIR,
) -> Dict[str, object]:
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"No existe el dataset {data_dir}. "
            "Ejecuta primero preparar_dataset_visual.py."
        )

    base = datasets.ImageFolder(data_dir)
    if len(base.classes) < 2:
        raise ValueError("El dataset debe tener al menos dos clases.")
    counts = np.bincount(base.targets)
    if counts.min() < 10:
        raise ValueError(
            "Cada clase necesita al menos diez imágenes para una división "
            "estratificada train/validación/test."
        )

    train_idx, val_idx, test_idx = particionar_indices(base.targets)
    train_transform, eval_transform = crear_transformaciones()
    train_data = datasets.ImageFolder(data_dir, transform=train_transform)
    eval_data = datasets.ImageFolder(data_dir, transform=eval_transform)
    train_loader = DataLoader(
        Subset(train_data, train_idx),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        Subset(eval_data, val_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        Subset(eval_data, test_idx),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    fijar_semillas()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo = crear_modelo(
        len(base.classes),
        pretrained=pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": modelo.layer4.parameters(), "lr": 1e-5},
            {"params": modelo.fc.parameters(), "lr": 1e-3},
        ],
        weight_decay=1e-4,
    )
    criterio = nn.CrossEntropyLoss()
    historial: List[Dict[str, float]] = []

    for epoch in range(epochs):
        modelo.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = modelo(images)
            loss = criterio(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * labels.size(0)

        val_loss, val_accuracy, _, _ = evaluar_loader(
            modelo, val_loader, criterio, device
        )
        historial.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss / len(train_idx),
                "validation_loss": val_loss,
                "validation_accuracy": val_accuracy,
            }
        )
        print(
            f"Época {epoch + 1}/{epochs}: "
            f"train_loss={historial[-1]['train_loss']:.4f}, "
            f"val_loss={val_loss:.4f}, val_accuracy={val_accuracy:.4f}"
        )

    test_loss, test_accuracy, etiquetas, predicciones = evaluar_loader(
        modelo,
        test_loader,
        criterio,
        device,
    )
    metrics: Dict[str, object] = {
        "architecture": "ResNet50",
        "pretrained_weights": (
            "ResNet50_Weights.DEFAULT" if pretrained else None
        ),
        "classes": base.classes,
        "class_counts": dict(zip(base.classes, counts.tolist())),
        "split_counts": {
            "train": len(train_idx),
            "validation": len(val_idx),
            "test": len(test_idx),
        },
        "epochs": epochs,
        "batch_size": batch_size,
        "device": str(device),
        "test_loss": test_loss,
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
        "confusion_matrix": confusion_matrix(
            etiquetas,
            predicciones,
            labels=list(range(len(base.classes))),
        ).tolist(),
        "history": historial,
        "dataset_source": str(data_dir.resolve()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / MODEL_PATH.name
    metrics_path = output_dir / METRICS_PATH.name
    torch.save(modelo.cpu().state_dict(), model_path)
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Accuracy de prueba: {test_accuracy:.4f}")
    print(f"Métricas guardadas en {metrics_path}")
    return metrics


def evaluar_loader(
    modelo: torch.nn.Module,
    loader: DataLoader,
    criterio: nn.Module,
    device: torch.device,
) -> Tuple[float, float, List[int], List[int]]:
    modelo.eval()
    loss_total = 0.0
    etiquetas: List[int] = []
    predicciones: List[int] = []
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = modelo(images)
            loss_total += criterio(logits, labels).item() * labels.size(0)
            predicciones.extend(logits.argmax(dim=1).cpu().tolist())
            etiquetas.extend(labels.cpu().tolist())
    return (
        loss_total / len(etiquetas),
        accuracy_score(etiquetas, predicciones),
        etiquetas,
        predicciones,
    )


@lru_cache(maxsize=2)
def cargar_modelo_inferencia(
    model_path: str,
    metrics_path: str,
    device_name: str,
    model_mtime_ns: int,
    metrics_mtime_ns: int,
) -> Tuple[torch.nn.Module, List[str], transforms.Compose]:
    metadata = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    classes = metadata["classes"]
    device = torch.device(device_name)
    modelo = crear_modelo(len(classes), pretrained=False).to(device)
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )
    modelo.load_state_dict(state_dict)
    modelo.eval()
    _, eval_transform = crear_transformaciones()
    return modelo, classes, eval_transform


def predecir_imagen(image_path: str | Path) -> Tuple[str, float]:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise FileNotFoundError(f"No se encontró la imagen: {image_path}")
    if not MODEL_PATH.is_file() or not METRICS_PATH.is_file():
        raise FileNotFoundError(
            "No se encontró el modelo visual entrenado. "
            "Ejecuta primero: python modelo_visual.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo, classes, eval_transform = cargar_modelo_inferencia(
        str(MODEL_PATH),
        str(METRICS_PATH),
        str(device),
        MODEL_PATH.stat().st_mtime_ns,
        METRICS_PATH.stat().st_mtime_ns,
    )

    with Image.open(image_path) as source:
        image = eval_transform(source.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        probabilities = torch.softmax(modelo(image), dim=1)[0]
    index = int(probabilities.argmax().item())
    return classes[index], float(probabilities[index].item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa ResNet50 para imágenes fósiles."
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--data-dir", type=Path, default=DATASET_DIR)
    args = parser.parse_args()
    metrics = entrenar_y_evaluar(
        epochs=args.epochs,
        batch_size=args.batch_size,
        data_dir=args.data_dir,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
