
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================
# CIFAR-10 is loaded from local image folders (NOT downloaded via
# torchvision.datasets.CIFAR10):
#
#   cifar10/training/<class_name>/*.png   (50,000 images)
#   cifar10/test/<class_name>/*.png       (10,000 images)

TRAIN_DIR = "./cifar10/training"
TEST_DIR = "./cifar10/test"

BATCH_SIZE = 128

transform = transforms.ToTensor()


# ==========================================
# 2. LOAD DATASETS WITH IMAGEFOLDER
# ==========================================

train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=transform)
test_dataset = datasets.ImageFolder(root=TEST_DIR, transform=transform)

assert train_dataset.classes == test_dataset.classes, \
    "Training and testing class labels do not match!"

assert len(train_dataset.classes) == 10, \
    "CIFAR-10 must contain exactly 10 classes."


# ==========================================
# 3. STANDARD DATALOADERS (used by evaluate.py)
# ==========================================

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0
)


# ==========================================
# 4. FAST IN-MEMORY LOADING (used for training)
# ==========================================
# Decoding 50,000 PNGs every epoch is the main bottleneck on a laptop.
# We decode each ImageFolder image ONCE, keep the whole dataset as a
# tensor on the GPU, and do batching/augmentation there.

def imagefolder_to_tensors(dataset, device):
    """Decode every image of an ImageFolder dataset into one tensor.

    Returns images as float tensor [N, 3, 32, 32] in [0, 1] (same as
    transforms.ToTensor) and labels as a long tensor [N].
    """
    images = np.stack([
        np.asarray(dataset.loader(path).convert("RGB"))
        for path, _ in dataset.samples
    ])
    images = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255.0)
        .to(device)
    )
    labels = torch.tensor(dataset.targets, dtype=torch.long, device=device)
    return images, labels


def augment_batch(images, padding=4):
    """GPU data augmentation: random crop (with zero padding) + horizontal flip."""
    batch_size, channels, height, width = images.shape
    device = images.device

    padded = F.pad(images, (padding, padding, padding, padding))

    offset_y = torch.randint(0, 2 * padding + 1, (batch_size,), device=device)
    offset_x = torch.randint(0, 2 * padding + 1, (batch_size,), device=device)

    rows = offset_y[:, None] + torch.arange(height, device=device)[None, :]
    cols = offset_x[:, None] + torch.arange(width, device=device)[None, :]

    cropped = padded[
        torch.arange(batch_size, device=device)[:, None, None, None],
        torch.arange(channels, device=device)[None, :, None, None],
        rows[:, None, :, None],
        cols[:, None, None, :],
    ]

    flip = torch.rand(batch_size, device=device) < 0.5
    cropped = torch.where(flip[:, None, None, None], cropped.flip(3), cropped)

    return cropped


def iterate_batches(images, labels, batch_size, shuffle=False, augment=False):
    """Yield (images, labels) mini-batches from in-memory tensors."""
    num_samples = images.shape[0]

    if shuffle:
        order = torch.randperm(num_samples, device=images.device)
    else:
        order = torch.arange(num_samples, device=images.device)

    for start in range(0, num_samples, batch_size):
        idx = order[start:start + batch_size]
        batch_images = images[idx]
        if augment:
            batch_images = augment_batch(batch_images)
        yield batch_images, labels[idx]


# ==========================================
# 5. DISPLAY DATASET INFORMATION
# ==========================================

if __name__ == "__main__":
    print("Dataset Information")
    print("-" * 40)
    print("Training images:", len(train_dataset))
    print("Testing images:", len(test_dataset))
    print("Classes:", train_dataset.classes)
    print("Class mapping:", train_dataset.class_to_idx)

    images, labels = next(iter(train_loader))

    print("\nBatch Information")
    print("-" * 40)
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("First 5 labels:", labels[:5].tolist())
