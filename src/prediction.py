import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# File paths
MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "leaflens_resnet18_finetuned_best.pth"
)

CLASS_NAMES_PATH = PROJECT_ROOT / "artifacts" / "class_names.json"

# Use CPU for local prediction
DEVICE = torch.device("cpu")

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    CLASS_NAMES = json.load(file)

if len(CLASS_NAMES) != 38:
    raise ValueError(f"Expected 38 classes, found {len(CLASS_NAMES)}")


# Recreate the ResNet18 architecture
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))

# Load the trained model weights
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model = model.to(DEVICE)
model.eval()


# Preprocess images exactly like the model's validation images
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict_image(image):
    """
    Predict the plant disease from a PIL image.
    Returns the top 3 classes and their probabilities.
    """

    # Ensure the image has 3 color channels
    image = image.convert("RGB")

    # Apply preprocessing and add the batch dimension
    image_tensor = image_transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    # Run model inference
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    # Get the 3 highest probabilities
    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=3,
        dim=1
    )

    # Convert results into readable Python data
    results = []

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0]
    ):
        results.append({
            "class_name": CLASS_NAMES[index.item()],
            "confidence": probability.item() * 100
        })

    return results
