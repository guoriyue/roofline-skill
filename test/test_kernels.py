import torch

N = 2048
A = torch.randn(N, N, device='cuda', dtype=torch.float32)
B = torch.randn(N, N, device='cuda', dtype=torch.float32)
v = torch.randn(N * 256, device='cuda', dtype=torch.float32)

# Warm up
torch.mm(A, B)
torch.cuda.synchronize()

# Kernel 1: vector add (memory-bound, low AI)
c = v + v

# Kernel 2: matmul (compute-bound, high AI)
C = torch.mm(A, B)

# Kernel 3: softmax (medium AI)
S = torch.softmax(A, dim=-1)

torch.cuda.synchronize()
print("Done.")
