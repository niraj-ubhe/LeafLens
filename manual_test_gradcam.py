"""Smoke-test Grad-CAM with a generated RGB image (no dataset file required)."""
from PIL import Image

from src.grad_cam import generate_gradcam
from src.prediction import predict_image


image = Image.new("RGB", (256, 256), color=(72, 128, 54))
prediction = predict_image(image)[0]
heatmap, overlay, predicted_class = generate_gradcam(
    image,
    target_class_index=prediction["class_index"],
)

assert heatmap.size == (224, 224)
assert overlay.size == (224, 224)
assert predicted_class == prediction["class_name"]
print("Predicted class:", predicted_class)
print("Grad-CAM heatmap:", heatmap.size)
print("Overlay:", overlay.size)
