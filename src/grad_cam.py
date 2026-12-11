
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image

from .prediction import model, image_transform, DEVICE, CLASS_NAMES


def generate_gradcam(image):

    # Convert image to RGB
    image = image.convert("RGB")

    # Preprocess image
    image_tensor = image_transform(image).unsqueeze(0)
    image_tensor = image_tensor.to(DEVICE)

    # Store activations and gradients
    activations = []
    gradients = []

    # Select the final convolutional layer
    target_layer = model.layer4[-1]

    # Capture activations during forward pass
    def forward_hook(module, input, output):
        activations.append(output)
        output.register_hook(
            lambda grad: gradients.append(grad)
        )

    # Register hook
    handle = target_layer.register_forward_hook(forward_hook)

    try:
        # Forward pass
        model.zero_grad()

        outputs = model(image_tensor)

        # Find predicted class
        predicted_index = outputs.argmax(dim=1).item()

        # Backpropagate predicted class score
        score = outputs[0, predicted_index]
        score.backward()

    finally:
        # Remove hook after use
        handle.remove()

    # Get captured activations and gradients
    activation = activations[0]
    gradient = gradients[0]

    # Calculate importance weights
    weights = gradient.mean(dim=(2, 3), keepdim=True)

    # Generate Grad-CAM
    cam = (weights * activation).sum(dim=1, keepdim=True)

    # Keep only positive values
    cam = F.relu(cam)

    # Resize heatmap to image size
    cam = F.interpolate(
        cam,
        size=(224, 224),
        mode="bilinear",
        align_corners=False
    )

    # Convert tensor to NumPy
    cam = cam.squeeze().detach().cpu().numpy()

    # Normalize heatmap between 0 and 1
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    # Convert heatmap to color
    heatmap = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # Convert BGR to RGB
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Resize original image
    original = image.resize((224, 224))
    original = np.array(original)

    # Combine original image and heatmap
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    # Convert result to PIL image
    overlay_image = Image.fromarray(overlay)

    predicted_class = CLASS_NAMES[predicted_index]

    return overlay_image, predicted_class
