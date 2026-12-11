
from PIL import Image
from src.prediction import predict_image

image = Image.open("docs/PotatoEarlyBlight2.jfif")

results = predict_image(image)

for result in results:
    print(
        result["class_name"],
        f'{result["confidence"]:.2f}%'
    )
