import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import torch
from triton_kernels.depthwise_horizontal_v2 import triton_depthwise_horizontal_v2

N, C, H, W = 16, 16, 64, 64

x = torch.randn(N, C, H, W, device="cuda", dtype=torch.float32)
weight = torch.randn(C, 1, 3, 3, device="cuda", dtype=torch.float32)

# First launch: warm-up / compilation
triton_depthwise_horizontal_v2(x, weight)

torch.cuda.synchronize()

# Second launch: NCU will profile this
triton_depthwise_horizontal_v2(x, weight)

torch.cuda.synchronize()


# ncu --metrics dram__bytes,dram__bytes_read,dram__bytes_write,smsp__sass_inst_executed_op_global_ld,smsp__sass_inst_executed_op_shared,smsp__warp_issue_stalled_barrier_per_warp_active --kernel-name regex:depthwise_horizontal_v2_kernel --launch-skip 1 --launch-count 1 python .\benchmarks\17_profile_horizontal_v2.py
# ==PROF== Connected to process 20352 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# ==PROF== Profiling "depthwise_horizontal_v2_kernel": 0%....50%....100% - 3 passes
# ==PROF== Disconnected from process 20352
# [20352] python.exe@127.0.0.1
#   depthwise_horizontal_v2_kernel (128, 16, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.6
#     Section: Command line profiler metrics
#     --------------------------------------------------------- ----------- ------------
#     Metric Name                                               Metric Unit Metric Value
#     --------------------------------------------------------- ----------- ------------
#     dram__bytes.avg                                                 Mbyte         4.19
#     dram__bytes.max                                                 Mbyte         4.20
#     dram__bytes.min                                                 Mbyte         4.19
#     dram__bytes.sum                                                 Mbyte         8.39
#     dram__bytes_read.avg                                            Mbyte         2.11
#     dram__bytes_read.max                                            Mbyte         2.11
#     dram__bytes_read.min                                            Mbyte         2.11
#     dram__bytes_read.sum                                            Mbyte         4.23
#     dram__bytes_write.avg                                           Mbyte         2.08
#     dram__bytes_write.max                                           Mbyte         2.08
#     dram__bytes_write.min                                           Mbyte         2.08
#     dram__bytes_write.sum                                           Mbyte         4.16
#     smsp__sass_inst_executed_op_global_ld.avg                        inst        3,456
#     smsp__sass_inst_executed_op_global_ld.max                        inst        3,645
#     smsp__sass_inst_executed_op_global_ld.min                        inst        3,375
#     smsp__sass_inst_executed_op_global_ld.sum                        inst     2,21,184
#     smsp__sass_inst_executed_op_shared.avg                           inst            0
#     smsp__sass_inst_executed_op_shared.max                           inst            0
#     smsp__sass_inst_executed_op_shared.min                           inst            0
#     smsp__sass_inst_executed_op_shared.sum                           inst            0
#     smsp__warp_issue_stalled_barrier_per_warp_active.max_rate                        1
#     smsp__warp_issue_stalled_barrier_per_warp_active.pct                %            0
#     smsp__warp_issue_stalled_barrier_per_warp_active.ratio                           0
#     --------------------------------------------------------- ----------- ------------

# PS D:\deep learning\research_paper\GPU\CIFAR10_Triton_Optimization> 
