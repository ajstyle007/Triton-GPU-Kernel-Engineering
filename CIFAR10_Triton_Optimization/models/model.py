import torch
import torch.nn as nn

from torchvision.models import (mobilenet_v3_small, MobileNet_V3_Small_Weights)

def create_model(num_classes=10):
    # Load ImageNet pretrained MobileNetV3-Small
    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(weights=weights)

    # Freeze entire backbone
    for param in model.features.parameters():
        param.requires_grad = False


    # Replace classifier output layer
    in_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(in_features, num_classes)

    return model


if __name__ == "__main__":

    model = create_model()

    print(model)

    # Parameter statistics
    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print("\nTotal parameters:", total_params)
    print("Trainable parameters:", trainable_params)

    # Test forward pass
    x = torch.randn(16, 3, 96, 96)

    with torch.no_grad():
        output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)