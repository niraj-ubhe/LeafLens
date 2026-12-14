"""Model loading and local image prediction for LeafLens."""
from functools import lru_cache
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CONFIG_PATH = ARTIFACTS_DIR / "inference_config.json"
CLASS_NAMES_PATH = ARTIFACTS_DIR / "class_names.json"
CLASS_TO_IDX_PATH = ARTIFACTS_DIR / "class_to_idx.json"


def _read_json(path: Path) -> dict | list:
    """Read a JSON file and give a useful error if it is missing or invalid."""
    if not path.is_file():
        raise FileNotFoundError(f"Required LeafLens file is missing: {path.name}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc


def _validate_class_mapping(
    class_names: list[str], class_to_idx: dict[str, int], expected_count: int
) -> None:
    """Ensure model output indices and human-readable labels cannot drift apart."""
    if expected_count != 38:
        raise ValueError(f"Expected a 38-class checkpoint, found {expected_count} classes.")
    if len(class_names) != expected_count:
        raise ValueError(f"Expected {expected_count} class names, found {len(class_names)}.")
    if len(class_to_idx) != expected_count:
        raise ValueError(f"Expected {expected_count} class mappings, found {len(class_to_idx)}.")

    indices = list(class_to_idx.values())
    if len(set(indices)) != expected_count or sorted(indices) != list(range(expected_count)):
        raise ValueError("class_to_idx.json must map every class to one unique index from 0 to 37.")

    for index, class_name in enumerate(class_names):
        if class_to_idx.get(class_name) != index:
            raise ValueError(
                f"Class mapping mismatch at index {index}: class_names.json contains "
                f"{class_name!r}, but class_to_idx.json does not map it to {index}."
            )


@lru_cache(maxsize=1)
def load_inference_assets():
    """Load and cache the checkpoint, labels, and the exact inference transform."""
    config = _read_json(CONFIG_PATH)
    class_names = _read_json(CLASS_NAMES_PATH)
    class_to_idx = _read_json(CLASS_TO_IDX_PATH)

    if config.get("architecture") != "ResNet18":
        raise ValueError(f"Unsupported model architecture: {config.get('architecture')!r}.")
    if not isinstance(class_names, list) or not isinstance(class_to_idx, dict):
        raise ValueError("Class mapping files must contain a JSON list and object.")

    num_classes = int(config.get("num_classes", -1))
    _validate_class_mapping(class_names, class_to_idx, num_classes)

    input_size = config.get("input_size")
    if input_size != [224, 224] or config.get("color_mode") != "RGB":
        raise ValueError("This checkpoint expects 224x224 RGB input.")
    normalization = config.get("normalization", {})
    mean = normalization.get("mean")
    std = normalization.get("std")
    if mean != [0.485, 0.456, 0.406] or std != [0.229, 0.224, 0.225]:
        raise ValueError("Inference normalization does not match the exported ImageNet settings.")

    checkpoint_relative_path = Path(config.get("checkpoint", ""))
    if checkpoint_relative_path.is_absolute() or ".." in checkpoint_relative_path.parts:
        raise ValueError("The checkpoint path in inference_config.json must be relative to artifacts/.")
    checkpoint_path = ARTIFACTS_DIR / checkpoint_relative_path
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "The Stage 2 model checkpoint is missing. Expected "
            "artifacts/" + checkpoint_relative_path.as_posix()
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    try:
        state_dict = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "The Stage 2 checkpoint is incompatible with the configured ResNet18 model."
        ) from exc

    model = model.to(device)
    model.eval()

    image_transform = transforms.Compose(
        [
            transforms.Resize(tuple(input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return model, class_names, image_transform, device


def predict_image(image: Image.Image) -> list[dict[str, str | float | int]]:
    """Return top-three class labels, output indices, and softmax scores."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image. Open the uploaded image before prediction.")

    model, class_names, image_transform, device = load_inference_assets()
    image_tensor = image.convert("RGB")
    image_tensor = image_transform(image_tensor).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(image_tensor)
        if logits.shape[1] != len(class_names):
            raise RuntimeError(
                f"Model returned {logits.shape[1]} outputs for {len(class_names)} labels."
            )
        probabilities = torch.softmax(logits, dim=1)
        top_probabilities, top_indices = torch.topk(probabilities, k=3, dim=1)

    return [
        {
            "class_index": int(index.item()),
            "class_name": class_names[int(index.item())],
            "confidence": float(probability.item() * 100),
        }
        for probability, index in zip(top_probabilities[0], top_indices[0])
    ]
