import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from models.model import create_model
from triton_kernels.batch_norm_module import TritonBatchNorm2d

device = "cuda"

model = create_model(num_classes=10).to(device)
checkpoint = torch.load(
    ROOT_DIR / "models" / "mobilenet_cifar10.pth",
    map_location=device,
    weights_only=True
)
model.load_state_dict(checkpoint)
model.eval()

bn = model.features[0][1]
triton_bn = TritonBatchNorm2d(bn).to(device)

torch.manual_seed(42)
x = torch.randn(16, 3, 96, 96, device=device)

with torch.inference_mode():
    conv_output = model.features[0][0](x)

    pytorch_output = bn(conv_output)
    triton_output = triton_bn(conv_output)

torch.cuda.synchronize()

diff = (pytorch_output - triton_output).abs()

print("Input shape:", conv_output.shape)
print("Maximum error:", diff.max().item())
print("Mean error:", diff.mean().item())
print("PyTorch output range:", pytorch_output.min().item(), pytorch_output.max().item())
print("Triton output range:", triton_output.min().item(), triton_output.max().item())
print(
    "Allclose:",
    torch.allclose(pytorch_output, triton_output, atol=1e-4, rtol=1e-4)
)