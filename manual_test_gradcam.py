
from PIL import Image
from src.grad_cam import generate_gradcam

# Load the test leaf image
image = Image.open("docs/PotatoEarlyBlight2.jfif")

# Generate Grad-CAM heatmap
heatmap, predicted_class = generate_gradcam(image)

# Save the output
heatmap.save("docs/gradcam_result.jpg")

print("Predicted class:", predicted_class)
print("Grad-CAM generated successfully!")
print("Saved at: docs/gradcam_result.jpg")
