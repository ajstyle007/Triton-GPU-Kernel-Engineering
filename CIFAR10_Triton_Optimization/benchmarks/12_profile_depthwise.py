import argparse
import torch
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from triton_kernels.depthwise_conv2d import triton_depthwise_conv2d
from triton_kernels.depthwise_conv2d_tiled import triton_depthwise_conv2d_tiled


parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["direct", "tiled"], required=True)
args = parser.parse_args()

# Same input for both kernels
N, C, H, W = 16, 16, 64, 64
K = 3

x = torch.randn(N, C, H, W, device="cuda", dtype=torch.float32)
weight = torch.randn(C, 1, K, K, device="cuda", dtype=torch.float32)

if args.mode == "direct":
    kernel = lambda: triton_depthwise_conv2d(
        x, weight, stride=1, padding=1, BLOCK_SIZE=128, num_warps=4
    )
else:
    kernel = lambda: triton_depthwise_conv2d_tiled(
        x, weight, padding=1, BLOCK_SIZE=128
    )

# First launch: compilation / warm-up
output = kernel()
torch.cuda.synchronize()

# Second launch: this is the one we'll profile
output = kernel()
torch.cuda.synchronize()

print(f"{args.mode} kernel completed. Output shape: {output.shape}")


# Select-String -Path .\triton_kernels\depthwise_conv2d.py, .\triton_kernels\depthwise_conv2d_tiled.py -Pattern "^def |^@triton.jit"   

# ncu --metrics dram__bytes,dram__bytes_read,dram__bytes_write,smsp__sass_inst_executed_op_shared,smsp__sass_inst_executed_op_shared_ld,smsp__sass_inst_executed_op_shared_st,smsp__sass_inst_executed_op_global_ld,smsp__warp_issue_stalled_barrier_per_warp_active --kernel-name regex:depthwise_conv2d_kernel --launch-skip 1 --launch-count 1 python .\benchmarks\12_profile_depthwise.py --mode direct
# ==PROF== Connected to process 12448 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# ==PROF== Profiling "depthwise_conv2d_kernel": 0%....50%....100% - 3 passes
# direct kernel completed. Output shape: torch.Size([16, 16, 64, 64])
# ==PROF== Disconnected from process 12448
# [12448] python.exe@127.0.0.1
#   depthwise_conv2d_kernel (8192, 1, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.6
#     Section: Command line profiler metrics
#     --------------------------------------------------------- ----------- ------------
#     Metric Name                                               Metric Unit Metric Value
#     --------------------------------------------------------- ----------- ------------
#     dram__bytes.avg                                                 Mbyte         4.19
#     dram__bytes.max                                                 Mbyte         4.20
#     dram__bytes.min                                                 Mbyte         4.19
#     dram__bytes.sum                                                 Mbyte         8.39
#     dram__bytes_read.avg                                            Mbyte         2.10
#     dram__bytes_read.max                                            Mbyte         2.10
#     dram__bytes_read.min                                            Mbyte         2.10
#     dram__bytes_read.sum                                            Mbyte         4.20
#     dram__bytes_write.avg                                           Mbyte         2.09
#     dram__bytes_write.max                                           Mbyte         2.10
#     dram__bytes_write.min                                           Mbyte         2.09
#     dram__bytes_write.sum                                           Mbyte         4.19
#     smsp__sass_inst_executed_op_global_ld.avg                        inst        9,168
#     smsp__sass_inst_executed_op_global_ld.max                        inst        9,699
#     smsp__sass_inst_executed_op_global_ld.min                        inst        8,943
#     smsp__sass_inst_executed_op_global_ld.sum                        inst     5,86,752
#     smsp__sass_inst_executed_op_shared.avg                           inst            0
#     smsp__sass_inst_executed_op_shared.max                           inst            0
#     smsp__sass_inst_executed_op_shared.min                           inst            0
#     smsp__sass_inst_executed_op_shared.sum                           inst            0
#     smsp__sass_inst_executed_op_shared_ld.avg                        inst            0
#     smsp__sass_inst_executed_op_shared_ld.max                        inst            0
#     smsp__sass_inst_executed_op_shared_ld.min                        inst            0
#     smsp__sass_inst_executed_op_shared_ld.sum                        inst            0
#     smsp__sass_inst_executed_op_shared_st.avg                        inst            0
#     smsp__sass_inst_executed_op_shared_st.max                        inst            0
#     smsp__sass_inst_executed_op_shared_st.min                        inst            0
#     smsp__sass_inst_executed_op_shared_st.sum                        inst            0
#     smsp__warp_issue_stalled_barrier_per_warp_active.max_rate                        1
#     smsp__warp_issue_stalled_barrier_per_warp_active.pct                %            0
#     smsp__warp_issue_stalled_barrier_per_warp_active.ratio                           0
#     --------------------------------------------------------- ----------- ------------



# ncu --metrics dram__bytes,dram__bytes_read,dram__bytes_write,smsp__sass_inst_executed_op_shared,smsp__sass_inst_executed_op_shared_ld,smsp__sass_inst_executed_op_shared_st,smsp__sass_inst_executed_op_global_ld,smsp__warp_issue_stalled_barrier_per_warp_active --kernel-name regex:depthwise_conv2d_tiled_kernel --launch-skip 1 --launch-count 1 python .\benchmarks\12_profile_depthwise.py --mode tiled
# ==PROF== Connected to process 19788 (C:\Users\kumar\AppData\Local\Programs\Python\Python312\python.exe)
# ==PROF== Profiling "depthwise_conv2d_tiled_kernel": 0%....50%....100% - 3 passes
# tiled kernel completed. Output shape: torch.Size([16, 16, 64, 64])
# ==PROF== Disconnected from process 19788
# [19788] python.exe@127.0.0.1
#   depthwise_conv2d_tiled_kernel (1, 16384, 1)x(128, 1, 1), Context 1, Stream 7, Device 0, CC 8.6
#     Section: Command line profiler metrics
#     --------------------------------------------------------- ----------- ------------
#     Metric Name                                               Metric Unit Metric Value
#     --------------------------------------------------------- ----------- ------------
#     dram__bytes.avg                                                 Mbyte         4.18
#     dram__bytes.max                                                 Mbyte         4.18
#     dram__bytes.min                                                 Mbyte         4.18
#     dram__bytes.sum                                                 Mbyte         8.36
#     dram__bytes_read.avg                                            Mbyte         2.10
#     dram__bytes_read.max                                            Mbyte         2.10
#     dram__bytes_read.min                                            Mbyte         2.10
#     dram__bytes_read.sum                                            Mbyte         4.20
#     dram__bytes_write.avg                                           Mbyte         2.08
#     dram__bytes_write.max                                           Mbyte         2.08
#     dram__bytes_write.min                                           Mbyte         2.08
#     dram__bytes_write.sum                                           Mbyte         4.16
#     smsp__sass_inst_executed_op_global_ld.avg                        inst       11,496
#     smsp__sass_inst_executed_op_global_ld.max                        inst       11,779
#     smsp__sass_inst_executed_op_global_ld.min                        inst       11,245
#     smsp__sass_inst_executed_op_global_ld.sum                        inst     7,35,744
#     smsp__sass_inst_executed_op_shared.avg                           inst       27,648
#     smsp__sass_inst_executed_op_shared.max                           inst       28,323
#     smsp__sass_inst_executed_op_shared.min                           inst       27,054
#     smsp__sass_inst_executed_op_shared.sum                           inst    17,69,472
#     smsp__sass_inst_executed_op_shared_ld.avg                        inst        9,216
#     smsp__sass_inst_executed_op_shared_ld.max                        inst        9,441
#     smsp__sass_inst_executed_op_shared_ld.min                        inst        9,018
#     smsp__sass_inst_executed_op_shared_ld.sum                        inst     5,89,824
#     smsp__sass_inst_executed_op_shared_st.avg                        inst       18,432
#     smsp__sass_inst_executed_op_shared_st.max                        inst       18,882
#     smsp__sass_inst_executed_op_shared_st.min                        inst       18,036
#     smsp__sass_inst_executed_op_shared_st.sum                        inst    11,79,648
#     smsp__warp_issue_stalled_barrier_per_warp_active.max_rate                        1
#     smsp__warp_issue_stalled_barrier_per_warp_active.pct                %        43.85
#     smsp__warp_issue_stalled_barrier_per_warp_active.ratio                        0.44
#     --------------------------------------------------------- ----------- ------------