import sys
import copy
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch

from models.model import create_model
from triton_kernels.batch_norm_module import TritonBatchNorm2d

device = "cuda"

# Load baseline
baseline = create_model(num_classes=10).to(device)

checkpoint = torch.load(
    ROOT_DIR / "models" / "mobilenet_cifar10.pth",
    map_location=device,
    weights_only=True
)


baseline.load_state_dict(checkpoint)
baseline.eval()

# Copy model
hybrid = copy.deepcopy(baseline)

# Replace ONLY the first BatchNorm
hybrid.features[0][1] = TritonBatchNorm2d(
    hybrid.features[0][1]
)

hybrid.eval()

# Same input
torch.manual_seed(42)
x = torch.randn(16, 3, 96, 96, device=device)

with torch.inference_mode():
    y_base = baseline(x)
    y_hybrid = hybrid(x)


torch.cuda.synchronize()

diff = (y_base - y_hybrid).abs()

print("Only first BN replaced")

print("Maximum error:", diff.max().item())
print("Mean error:", diff.mean().item())

print(
    "Allclose:",
    torch.allclose(
        y_base, y_hybrid,
        atol=1e-4,
        rtol=1e-4
    )
)

print(
    "Same predictions:",
    torch.equal(
        y_base.argmax(dim=1),
        y_hybrid.argmax(dim=1)
    )
)
