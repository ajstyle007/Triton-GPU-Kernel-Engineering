import torch
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
import os

# Configuration
# DATA_DIR = "../data"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMAGE_SIZE = 96
BATCH_SIZE = 16
NUM_WORKERS = 0

# CLASSES = ["airplane", "automobile", "bird", "cat", "deer"]
CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]

# ImageNet normalization
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Transforms
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

# Download CIFAR-10
train_dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=transform)

# # Select first 5 classes
# class_indices = [
#     i for i, (_, label) in enumerate(train_dataset)
#     if label in range(5)
# ]

class_indices = list(range(len(train_dataset)))

dataset = Subset(train_dataset, class_indices)

# Train / Validation split
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_data, val_data = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))

# DataLoaders
train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)

val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

# Verification
images, labels = next(iter(train_loader))

print("\nDataset preparation complete!")
print("Classes:", CLASSES)
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Image batch shape:", images.shape)
print("Labels shape:", labels.shape)
print("Image dtype:", images.dtype)
print("Image device:", images.device)
print("GPU available:", torch.cuda.is_available())