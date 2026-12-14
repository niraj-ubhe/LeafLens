"""Grad-CAM visualization for the active LeafLens ResNet18 checkpoint."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .prediction import load_inference_assets


def generate_gradcam(
    image: Image.Image, target_class_index: int | None = None
) -> tuple[Image.Image, Image.Image, str]:
    """Return heatmap, overlay, and class name for the requested output class."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL Image for Grad-CAM.")

    model, class_names, image_transform, device = load_inference_assets()
    rgb_image = image.convert("RGB")
    model_input = image_transform(rgb_image).unsqueeze(0).to(device)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []
    target_layer = model.layer4[-1]

    def capture_activations(_module, _inputs, output):
        activations.append(output)
        output.register_hook(lambda gradient: gradients.append(gradient))

    hook_handle = target_layer.register_forward_hook(capture_activations)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(model_input)
            predicted_index = int(logits.argmax(dim=1).item())
            class_index = (
                predicted_index if target_class_index is None else int(target_class_index)
            )
            if not 0 <= class_index < len(class_names):
                raise ValueError(
                    f"Target class index must be between 0 and {len(class_names) - 1}."
                )
            logits[0, class_index].backward()
    finally:
        hook_handle.remove()
        model.zero_grad(set_to_none=True)

    if not activations or not gradients:
        model.zero_grad(set_to_none=True)
        raise RuntimeError("Grad-CAM did not capture activations and gradients.")

    activation = activations[0]
    gradient = gradients[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False,
    )[0, 0].detach().cpu().numpy()

    cam_min = float(cam.min())
    cam_max = float(cam.max())
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    heatmap_rgb = cv2.applyColorMap(
        np.uint8(np.clip(cam, 0.0, 1.0) * 255),
        cv2.COLORMAP_JET,
    )
    heatmap_rgb = cv2.cvtColor(heatmap_rgb, cv2.COLOR_BGR2RGB)
    model_view = np.asarray(rgb_image.resize((224, 224)), dtype=np.uint8)
    overlay_rgb = cv2.addWeighted(model_view, 0.6, heatmap_rgb, 0.4, 0)

    model.zero_grad(set_to_none=True)
    return (
        Image.fromarray(heatmap_rgb),
        Image.fromarray(overlay_rgb),
        class_names[class_index],
    )
