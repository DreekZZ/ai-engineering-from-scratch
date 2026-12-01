import torch, time

size = 5000
device = "mps" if torch.backends.mps.is_available() else "cpu"
print("Using:", device)

a = torch.randn(size, size)
b = torch.randn(size, size)

start = time.time()
c = a @ b
cpu_time = time.time() - start
print(f"CPU: {cpu_time:.3f}s")

if device == "mps":
    a_g, b_g = a.to("mps"), b.to("mps")
    _ = a_g @ b_g  # warm up
    torch.mps.synchronize()
    start = time.time()
    c_g = a_g @ b_g
    torch.mps.synchronize()
    gpu_time = time.time() - start
    print(f"GPU: {gpu_time:.3f}s")
    print(f"Speedup: {cpu_time / gpu_time:.0f}x")
