"""Smoke-test inference with a generated RGB image (no dataset file required)."""
from PIL import Image

from src.prediction import load_inference_assets, predict_image


model, class_names, _transform, device = load_inference_assets()
print("Device:", device)
print("Output classes:", model.fc.out_features)
print("Class names:", len(class_names))

image = Image.new("RGB", (256, 256), color=(72, 128, 54))
results = predict_image(image)
assert len(results) == 3
assert all(0 <= result["class_index"] < len(class_names) for result in results)
for result in results:
    print(result["class_index"], result["class_name"], f"{result['confidence']:.2f}%")
