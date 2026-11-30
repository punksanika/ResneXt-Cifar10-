import torch
import torch.nn as nn
import torch.optim as optim

from model import ResNeXtCIFAR10
# NOTE: this is the original single-run script. The assignment experiments
# (2 learning rates x 3 optimizers) are run with compare_experiments.py.
from dataset import train_loader, train_dataset


# 1. Select the device
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)


# 2. Create the model
model = ResNeXtCIFAR10(
    num_classes=10,
    cardinality=8
).to(device)


# 3. Define the loss function and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=5e-4
)


# 4. Train the model
epochs = 5

for epoch in range(epochs):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        # Clear gradients from the previous batch
        optimizer.zero_grad()

        # Forward pass
        outputs = model(images)

        # Calculate prediction error
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Track loss and accuracy
        running_loss += loss.item()

        predicted = outputs.argmax(dim=1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / len(train_loader)
    epoch_accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"Loss: {epoch_loss:.4f} "
        f"Training Accuracy: {epoch_accuracy:.2f}%"
    )


# 5. Save the trained model
checkpoint = {
    "model_state_dict": model.state_dict(),
    "class_names": train_dataset.classes,
    "class_to_idx": train_dataset.class_to_idx,
    "cardinality": 8
}

torch.save(checkpoint, "resnext_cifar10.pth")

print("Training complete!")
print("Model saved as resnext_cifar10.pth")