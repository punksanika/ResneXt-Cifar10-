import sys
import torch
from PIL import Image
from torchvision import transforms

from model import ResNeXtCIFAR10


# 1. Check that an image path was provided
if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path> [checkpoint_path]")
    sys.exit(1)

image_path = sys.argv[1]


# 2. Select the device
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")


# 3. Load the saved model
checkpoint = torch.load(
    sys.argv[2] if len(sys.argv) > 2 else "results/checkpoints/Adam_lr_1e-03_final.pth",
    map_location=device,
    weights_only=True
)

model = ResNeXtCIFAR10(
    num_classes=10,
    cardinality=checkpoint["cardinality"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

class_names = checkpoint["class_names"]


# 4. Prepare the image
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

image = Image.open(image_path).convert("RGB")
image_tensor = transform(image).unsqueeze(0).to(device)


# 5. Predict the class
with torch.no_grad():
    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted_index = probabilities.max(dim=1)

predicted_class = class_names[predicted_index.item()]

print("Predicted class:", predicted_class)
print(f"Model confidence: {confidence.item() * 100:.2f}%")