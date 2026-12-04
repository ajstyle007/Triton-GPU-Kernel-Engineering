import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def conv2d_kernel(input_ptr, kernel_ptr, output_ptr, H: tl.constexpr, W: tl.constexpr, 
                  KH: tl.constexpr, KW: tl.constexpr, OUT_W: tl.constexpr):

    # One program calculates one output element
    pid = tl.program_id(0)

    # Output coordinates
    out_row = pid // OUT_W
    out_col = pid % OUT_W

    # Accumulator
    acc = tl.full((), 0.0, dtype=tl.float32)

    # Iterate over kernel elements
    for i in range(KH):
        for j in range(KW):

            # Input coordinates
            input_row = out_row + i
            input_col = out_col + j

            # Flattened offsets
            input_offset = input_row * W + input_col
            kernel_offset = i * KW + j

            # Load values
            x = tl.load(input_ptr + input_offset)
            k = tl.load(kernel_ptr + kernel_offset)

            # Multiply and accumulate
            acc += x * k

    # Store output
    tl.store(output_ptr + pid, acc)


def main():

    # # Input: 3x3 matrix
    # A = torch.tensor(
    #     [[
    #         [1., 2., 3.],
    #         [4., 5., 6.],
    #         [7., 8., 9.]
    #     ]],
    #     device="cuda"
    # ).unsqueeze(0)

    # # Filter: 2x2 matrix
    # K = torch.tensor(
    #     [[
    #         [[1., 0.],
    #          [0., -1.]]
    #     ]],
    #     device="cuda"
    # )

    A = torch.randn((1, 1, 8, 8), device="cuda") #input matrix 
    K = torch.randn((1, 1, 3, 3), device="cuda") #kernel

    # PyTorch reference
    output = F.conv2d(A, K)

    print("Input:", A)
    print("Kernel:", K)
    print("PyTorch Output:", output)

    OUT_H, OUT_W = output.shape[2], output.shape[3]

    H, W = A.shape[2], A.shape[3]
    KH, KW = K.shape[2], K.shape[3]
    

    for pid in range(OUT_H * OUT_W):

        out_row = pid // OUT_W
        out_col = pid % OUT_W

        print(f"\nProgram {pid}: ({out_row}, {out_col})")

        for i in range(KH):
            for j in range(KW):

                input_row = out_row + i
                input_col = out_col + j

                offset = input_row * W + input_col

                print(
                    f"Input ({input_row}, {input_col}), "
                    f"Offset: {offset}, "
                    f"Value: {A[0, 0, input_row, input_col].item()}"
                )


    # Dimensions
    H, W = A.shape[2], A.shape[3]
    KH, KW = K.shape[2], K.shape[3]

    OUT_H = H - KH + 1
    OUT_W = W - KW + 1

    # Allocate output
    triton_output = torch.empty((1, 1, OUT_H, OUT_W), device="cuda", dtype=torch.float32)

    # Grid: one program per output element
    grid = (OUT_H * OUT_W,)

    # Launch
    conv2d_kernel[grid](A, K, triton_output, H, W, KH, KW, OUT_W)

    print("PyTorch Output:", output)
    print("Triton Output:", triton_output)

    print("Correct:", torch.allclose(output, triton_output))
    

if __name__ == "__main__":
    main()


# Property	                    Value
# Input shape	               [1, 1, 8, 8]
# Kernel shape	               [1, 1, 3, 3]
# Output shape	               [1, 1, 6, 6]
# Total output elements	         36
# Triton programs	             36
# Correctness	                True


# output

# Input: tensor([[[[ 0.0273, -1.0381,  0.0675,  0.3008,  1.6229, -0.6228,  0.7474,
#            -0.7685],
#           [ 0.5914,  0.0354,  0.3660,  1.0783,  1.2689, -0.0558,  0.5013,
#             0.2386],
#           [ 0.2554, -0.0372, -1.6941,  1.3138,  0.5076,  0.9710, -0.7466,
#             0.7387],
#           [ 0.9496, -0.0919,  1.5550,  1.0771, -0.4472,  0.0229,  0.1936,
#            -0.9025],
#           [-1.1847,  0.6038, -1.0063, -0.3749,  1.1055,  1.8645, -1.4437,
#            -1.1207],
#           [-0.3854,  0.6482, -0.2133, -2.3746,  0.7977,  1.3997,  0.5441,
#             0.3176],
#           [ 2.3137, -0.9713,  1.0876,  1.1174,  0.3476,  0.3944, -1.9503,
#             0.5659],
#           [-0.9936,  0.5109, -0.4076, -1.4133, -0.6153, -0.8555, -0.3176,
#            -0.7894]]]], device='cuda:0')
# Kernel: tensor([[[[-0.6855,  0.0936,  0.2091],
#           [-2.0392,  1.0023, -1.3007],
#           [-1.1147,  1.1898, -0.6709]]]], device='cuda:0')
# PyTorch Output: tensor([[[[-0.9407, -3.1827,  2.1162, -2.5510, -3.2196, -1.8243],
#           [-0.8915, -1.8655,  4.0748, -5.8136,  0.5349, -2.7438],
#           [-1.8698, -1.1323, -0.1856, -2.8422,  2.2247, -2.3042],
#           [ 5.3393, -0.7018, -3.9431,  1.3291,  2.2524, -5.1037],
#           [-2.0933,  2.5936, -2.2127,  3.4749, -0.4265, -7.5093],
#           [-4.8369,  0.5503, -2.2736,  0.9692,  1.8021, -3.2317]]]],
#        device='cuda:0')

# Program 0: (0, 0)
# Input (0, 0), Offset: 0, Value: 0.02725369669497013
# Input (0, 1), Offset: 1, Value: -1.0381118059158325
# Input (0, 2), Offset: 2, Value: 0.06752240657806396
# Input (1, 0), Offset: 8, Value: 0.5914030075073242
# Input (1, 1), Offset: 9, Value: 0.03539293259382248
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (2, 0), Offset: 16, Value: 0.255430668592453
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024

# Program 1: (0, 1)
# Input (0, 1), Offset: 1, Value: -1.0381118059158325
# Input (0, 2), Offset: 2, Value: 0.06752240657806396
# Input (0, 3), Offset: 3, Value: 0.3007712662220001
# Input (1, 1), Offset: 9, Value: 0.03539293259382248
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633

# Program 2: (0, 2)
# Input (0, 2), Offset: 2, Value: 0.06752240657806396
# Input (0, 3), Offset: 3, Value: 0.3007712662220001
# Input (0, 4), Offset: 4, Value: 1.6228655576705933
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852

# Program 3: (0, 3)
# Input (0, 3), Offset: 3, Value: 0.3007712662220001
# Input (0, 4), Offset: 4, Value: 1.6228655576705933
# Input (0, 5), Offset: 5, Value: -0.6227675676345825
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834

# Program 4: (0, 4)
# Input (0, 4), Offset: 4, Value: 1.6228655576705933
# Input (0, 5), Offset: 5, Value: -0.6227675676345825
# Input (0, 6), Offset: 6, Value: 0.7474120855331421
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (1, 6), Offset: 14, Value: 0.5012713074684143
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053

# Program 5: (0, 5)
# Input (0, 5), Offset: 5, Value: -0.6227675676345825
# Input (0, 6), Offset: 6, Value: 0.7474120855331421
# Input (0, 7), Offset: 7, Value: -0.7685071229934692
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (1, 6), Offset: 14, Value: 0.5012713074684143
# Input (1, 7), Offset: 15, Value: 0.23860904574394226
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053
# Input (2, 7), Offset: 23, Value: 0.7386841177940369

# Program 6: (1, 0)
# Input (1, 0), Offset: 8, Value: 0.5914030075073242
# Input (1, 1), Offset: 9, Value: 0.03539293259382248
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (2, 0), Offset: 16, Value: 0.255430668592453
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (3, 0), Offset: 24, Value: 0.9496467709541321
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395

# Program 7: (1, 1)
# Input (1, 1), Offset: 9, Value: 0.03539293259382248
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794

# Program 8: (1, 2)
# Input (1, 2), Offset: 10, Value: 0.36600199341773987
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188

# Program 9: (1, 3)
# Input (1, 3), Offset: 11, Value: 1.078298807144165
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583

# Program 10: (1, 4)
# Input (1, 4), Offset: 12, Value: 1.2689193487167358
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (1, 6), Offset: 14, Value: 0.5012713074684143
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604

# Program 11: (1, 5)
# Input (1, 5), Offset: 13, Value: -0.05582006648182869
# Input (1, 6), Offset: 14, Value: 0.5012713074684143
# Input (1, 7), Offset: 15, Value: 0.23860904574394226
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053
# Input (2, 7), Offset: 23, Value: 0.7386841177940369
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604
# Input (3, 7), Offset: 31, Value: -0.9025389552116394

# Program 12: (2, 0)
# Input (2, 0), Offset: 16, Value: 0.255430668592453
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (3, 0), Offset: 24, Value: 0.9496467709541321
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (4, 0), Offset: 32, Value: -1.1846568584442139
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753

# Program 13: (2, 1)
# Input (2, 1), Offset: 17, Value: -0.03718927130103111
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261

# Program 14: (2, 2)
# Input (2, 2), Offset: 18, Value: -1.694088101387024
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023

# Program 15: (2, 3)
# Input (2, 3), Offset: 19, Value: 1.3137941360473633
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295

# Program 16: (2, 4)
# Input (2, 4), Offset: 20, Value: 0.5075576901435852
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089

# Program 17: (2, 5)
# Input (2, 5), Offset: 21, Value: 0.9709622859954834
# Input (2, 6), Offset: 22, Value: -0.7466390132904053
# Input (2, 7), Offset: 23, Value: 0.7386841177940369
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604
# Input (3, 7), Offset: 31, Value: -0.9025389552116394
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089
# Input (4, 7), Offset: 39, Value: -1.120746374130249

# Program 18: (3, 0)
# Input (3, 0), Offset: 24, Value: 0.9496467709541321
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (4, 0), Offset: 32, Value: -1.1846568584442139
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (5, 0), Offset: 40, Value: -0.3853992819786072
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767

# Program 19: (3, 1)
# Input (3, 1), Offset: 25, Value: -0.09188979864120483
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504

# Program 20: (3, 2)
# Input (3, 2), Offset: 26, Value: 1.5550007820129395
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884

# Program 21: (3, 3)
# Input (3, 3), Offset: 27, Value: 1.0771247148513794
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979

# Program 22: (3, 4)
# Input (3, 4), Offset: 28, Value: -0.4471909701824188
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417

# Program 23: (3, 5)
# Input (3, 5), Offset: 29, Value: 0.022946717217564583
# Input (3, 6), Offset: 30, Value: 0.19361020624637604
# Input (3, 7), Offset: 31, Value: -0.9025389552116394
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089
# Input (4, 7), Offset: 39, Value: -1.120746374130249
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417
# Input (5, 7), Offset: 47, Value: 0.3175716996192932

# Program 24: (4, 0)
# Input (4, 0), Offset: 32, Value: -1.1846568584442139
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (5, 0), Offset: 40, Value: -0.3853992819786072
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (6, 0), Offset: 48, Value: 2.3137052059173584
# Input (6, 1), Offset: 49, Value: -0.9713115692138672
# Input (6, 2), Offset: 50, Value: 1.08759343624115

# Program 25: (4, 1)
# Input (4, 1), Offset: 33, Value: 0.6038191318511963
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (6, 1), Offset: 49, Value: -0.9713115692138672
# Input (6, 2), Offset: 50, Value: 1.08759343624115
# Input (6, 3), Offset: 51, Value: 1.1174001693725586

# Program 26: (4, 2)
# Input (4, 2), Offset: 34, Value: -1.006291151046753
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (6, 2), Offset: 50, Value: 1.08759343624115
# Input (6, 3), Offset: 51, Value: 1.1174001693725586
# Input (6, 4), Offset: 52, Value: 0.3475990295410156

# Program 27: (4, 3)
# Input (4, 3), Offset: 35, Value: -0.3749386668205261
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (6, 3), Offset: 51, Value: 1.1174001693725586
# Input (6, 4), Offset: 52, Value: 0.3475990295410156
# Input (6, 5), Offset: 53, Value: 0.39435771107673645

# Program 28: (4, 4)
# Input (4, 4), Offset: 36, Value: 1.105544924736023
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417
# Input (6, 4), Offset: 52, Value: 0.3475990295410156
# Input (6, 5), Offset: 53, Value: 0.39435771107673645
# Input (6, 6), Offset: 54, Value: -1.950305700302124

# Program 29: (4, 5)
# Input (4, 5), Offset: 37, Value: 1.8645312786102295
# Input (4, 6), Offset: 38, Value: -1.4437311887741089
# Input (4, 7), Offset: 39, Value: -1.120746374130249
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417
# Input (5, 7), Offset: 47, Value: 0.3175716996192932
# Input (6, 5), Offset: 53, Value: 0.39435771107673645
# Input (6, 6), Offset: 54, Value: -1.950305700302124
# Input (6, 7), Offset: 55, Value: 0.5659058690071106

# Program 30: (5, 0)
# Input (5, 0), Offset: 40, Value: -0.3853992819786072
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (6, 0), Offset: 48, Value: 2.3137052059173584
# Input (6, 1), Offset: 49, Value: -0.9713115692138672
# Input (6, 2), Offset: 50, Value: 1.08759343624115
# Input (7, 0), Offset: 56, Value: -0.9936394095420837
# Input (7, 1), Offset: 57, Value: 0.5109418034553528
# Input (7, 2), Offset: 58, Value: -0.40764904022216797

# Program 31: (5, 1)
# Input (5, 1), Offset: 41, Value: 0.6481910347938538
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (6, 1), Offset: 49, Value: -0.9713115692138672
# Input (6, 2), Offset: 50, Value: 1.08759343624115
# Input (6, 3), Offset: 51, Value: 1.1174001693725586
# Input (7, 1), Offset: 57, Value: 0.5109418034553528
# Input (7, 2), Offset: 58, Value: -0.40764904022216797
# Input (7, 3), Offset: 59, Value: -1.4133334159851074

# Program 32: (5, 2)
# Input (5, 2), Offset: 42, Value: -0.21332545578479767
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (6, 2), Offset: 50, Value: 1.08759343624115
# Input (6, 3), Offset: 51, Value: 1.1174001693725586
# Input (6, 4), Offset: 52, Value: 0.3475990295410156
# Input (7, 2), Offset: 58, Value: -0.40764904022216797
# Input (7, 3), Offset: 59, Value: -1.4133334159851074
# Input (7, 4), Offset: 60, Value: -0.6152732372283936

# Program 33: (5, 3)
# Input (5, 3), Offset: 43, Value: -2.374558448791504
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (6, 3), Offset: 51, Value: 1.1174001693725586
# Input (6, 4), Offset: 52, Value: 0.3475990295410156
# Input (6, 5), Offset: 53, Value: 0.39435771107673645
# Input (7, 3), Offset: 59, Value: -1.4133334159851074
# Input (7, 4), Offset: 60, Value: -0.6152732372283936
# Input (7, 5), Offset: 61, Value: -0.8554558753967285

# Program 34: (5, 4)
# Input (5, 4), Offset: 44, Value: 0.7976993918418884
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417
# Input (6, 4), Offset: 52, Value: 0.3475990295410156
# Input (6, 5), Offset: 53, Value: 0.39435771107673645
# Input (6, 6), Offset: 54, Value: -1.950305700302124
# Input (7, 4), Offset: 60, Value: -0.6152732372283936
# Input (7, 5), Offset: 61, Value: -0.8554558753967285
# Input (7, 6), Offset: 62, Value: -0.3175709843635559

# Program 35: (5, 5)
# Input (5, 5), Offset: 45, Value: 1.399666428565979
# Input (5, 6), Offset: 46, Value: 0.5440708994865417
# Input (5, 7), Offset: 47, Value: 0.3175716996192932
# Input (6, 5), Offset: 53, Value: 0.39435771107673645
# Input (6, 6), Offset: 54, Value: -1.950305700302124
# Input (6, 7), Offset: 55, Value: 0.5659058690071106
# Input (7, 5), Offset: 61, Value: -0.8554558753967285
# Input (7, 6), Offset: 62, Value: -0.3175709843635559
# Input (7, 7), Offset: 63, Value: -0.7893999218940735
# PyTorch Output: tensor([[[[-0.9407, -3.1827,  2.1162, -2.5510, -3.2196, -1.8243],
#           [-0.8915, -1.8655,  4.0748, -5.8136,  0.5349, -2.7438],
#           [-1.8698, -1.1323, -0.1856, -2.8422,  2.2247, -2.3042],
#           [ 5.3393, -0.7018, -3.9431,  1.3291,  2.2524, -5.1037],
#           [-2.0933,  2.5936, -2.2127,  3.4749, -0.4265, -7.5093],
#           [-4.8369,  0.5503, -2.2736,  0.9692,  1.8021, -3.2317]]]],
#        device='cuda:0')
# Triton Output: tensor([[[[-0.9407, -3.1827,  2.1162, -2.5510, -3.2196, -1.8243],
#           [-0.8915, -1.8655,  4.0748, -5.8136,  0.5349, -2.7438],
#           [-1.8698, -1.1323, -0.1856, -2.8422,  2.2247, -2.3042],
#           [ 5.3393, -0.7018, -3.9431,  1.3291,  2.2524, -5.1037],
#           [-2.0933,  2.5936, -2.2127,  3.4749, -0.4265, -7.5093],
#           [-4.8369,  0.5503, -2.2736,  0.9692,  1.8021, -3.2317]]]],
#        device='cuda:0')
# Correct: True