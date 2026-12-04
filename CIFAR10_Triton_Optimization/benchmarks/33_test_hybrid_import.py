import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from triton_kernels.hybrid_model import replace_selected_layers

print("Hybrid integration module imported successfully!")