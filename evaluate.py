import sys
import torch

from model import ResNeXtCIFAR10
from dataset import test_loader, test_dataset


# 1. Select the device
if torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

print("Using device:", device)


# 2. Load the saved model checkpoint
checkpoint = torch.load(
    sys.argv[1] if len(sys.argv) > 1 else "results/checkpoints/Adam_lr_1e-03_final.pth",
    map_location=device,
    weights_only=True
)

model = ResNeXtCIFAR10(
    num_classes=10,
    cardinality=checkpoint["cardinality"]
).to(device)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

class_names = test_dataset.classes


# 3. Evaluate the model
correct = 0
total = 0

class_correct = [0] * len(class_names)
class_total = [0] * len(class_names)

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predicted = outputs.argmax(dim=1)

        correct += (predicted == labels).sum().item()
        total += labels.size(0)

        for i in range(len(labels)):
            label = labels[i].item()
            prediction = predicted[i].item()

            class_total[label] += 1

            if prediction == label:
                class_correct[label] += 1


# 4. Print overall accuracy
test_accuracy = 100 * correct / total

print("\nTest Results")
print("-" * 35)
print("Correct predictions:", correct)
print("Total test images:", total)
print(f"Test Accuracy: {test_accuracy:.2f}%")


# 5. Print accuracy for each class
print("\nAccuracy by Class")
print("-" * 35)

for i, name in enumerate(class_names):
    if class_total[i] > 0:
        accuracy = 100 * class_correct[i] / class_total[i]
        print(f"{name}: {accuracy:.2f}%")