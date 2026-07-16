"""
TUGAS ANALISIS A1 - Perbandingan Backbone: ResNet-18 vs EfficientNet-B0
Modul 2: Object Detection, Segmentation, dan Transfer Learning

Jalankan: python 03_analysis_A1_backbone_compare.py
"""

import torch
import torch.nn as nn
import torchvision.models as models
import time
import timm

# ============================================================
# FUNGSI HITUNG PARAMETER
# ============================================================
def count_parameters(model):
    """Menghitung total parameter yang bisa dilatih."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_all_parameters(model):
    """Menghitung semua parameter (terlatih + frozen)."""
    return sum(p.numel() for p in model.parameters())

# ============================================================
# FUNGSI HITUNG LATENCY
# ============================================================
def measure_latency(model, input_size=(1, 3, 224, 224), n_runs=50, device='cpu'):
    """
    Mengukur rata-rata waktu inferensi model.
    n_runs: jumlah run untuk averaging
    """
    model = model.to(device)
    model.eval()
    dummy_input = torch.randn(input_size).to(device)

    # Warmup runs
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Timing runs
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            start = time.perf_counter()
            _ = model(dummy_input)
            end = time.perf_counter()
            times.append((end - start) * 1000)  # konversi ke ms

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)
    return avg_ms, min_ms, max_ms

# ============================================================
# FUNGSI HITUNG MODEL SIZE
# ============================================================
def get_model_size_mb(model):
    """Menghitung ukuran model dalam MB."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    size_mb = (param_size + buffer_size) / 1024 / 1024
    return size_mb

# ============================================================
# FUNGSI HITUNG FLOPs (estimasi sederhana)
# ============================================================
def estimate_flops(model, input_size=(1, 3, 224, 224)):
    """Estimasi FLOPs menggunakan hook."""
    flops = [0]
    hooks = []

    def conv_hook(module, input, output):
        batch_size, in_channels, in_h, in_w = input[0].size()
        out_channels, out_h, out_w = output.size()[1:]
        kh, kw = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
        flops[0] += batch_size * out_channels * out_h * out_w * in_channels * kh * kw * 2

    def linear_hook(module, input, output):
        batch_size = input[0].size(0)
        flops[0] += batch_size * module.in_features * module.out_features * 2

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            hooks.append(module.register_forward_hook(conv_hook))
        elif isinstance(module, nn.Linear):
            hooks.append(module.register_forward_hook(linear_hook))

    with torch.no_grad():
        dummy_input = torch.randn(input_size)
        model(dummy_input)

    for hook in hooks:
        hook.remove()

    return flops[0] / 1e9  # konversi ke GFLOPs

# ============================================================
# LOAD MODEL
# ============================================================
print("=" * 60)
print("  ANALISIS A1: Perbandingan Backbone")
print("  ResNet-18  vs  EfficientNet-B0")
print("=" * 60)

print("\n[1/3] Memuat model...")
resnet18 = models.resnet18(weights="DEFAULT")
efficientnet_b0 = models.efficientnet_b0(weights="DEFAULT")

# Set ke eval mode
resnet18.eval()
efficientnet_b0.eval()

# ============================================================
# HITUNG METRICS
# ============================================================
print("[2/3] Menghitung metrics...")

# Parameter count
resnet18_params = count_parameters(resnet18)
effnet_params = count_parameters(efficientnet_b0)

# Model size
resnet18_size = get_model_size_mb(resnet18)
effnet_size = get_model_size_mb(efficientnet_b0)

# FLOPs
print("   Menghitung FLOPs ResNet-18...")
resnet18_flops = estimate_flops(resnet18)
print("   Menghitung FLOPs EfficientNet-B0...")
effnet_flops = estimate_flops(efficientnet_b0)

# Latency
print("   Mengukur latency ResNet-18 (50 runs)...")
resnet18_avg, resnet18_min, resnet18_max = measure_latency(resnet18)

print("   Mengukur latency EfficientNet-B0 (50 runs)...")
effnet_avg, effnet_min, effnet_max = measure_latency(efficientnet_b0)

# ============================================================
# PRINT HASIL
# ============================================================
print("\n[3/3] Hasil Perbandingan:")
print("\n" + "=" * 65)
print(f"{'Metric':<35} {'ResNet-18':>12} {'EfficientNet-B0':>15}")
print("=" * 65)
print(f"{'Parameter (trainable)':<35} {resnet18_params/1e6:>10.2f}M {effnet_params/1e6:>13.2f}M")
print(f"{'Model Size (MB)':<35} {resnet18_size:>10.1f}  {effnet_size:>13.1f} ")
print(f"{'FLOPs (GFLOPs, estimasi)':<35} {resnet18_flops:>10.2f}  {effnet_flops:>13.2f} ")
print(f"{'Latency Avg (ms, CPU)':<35} {resnet18_avg:>10.1f}  {effnet_avg:>13.1f} ")
print(f"{'Latency Min (ms, CPU)':<35} {resnet18_min:>10.1f}  {effnet_min:>13.1f} ")
print(f"{'Latency Max (ms, CPU)':<35} {resnet18_max:>10.1f}  {effnet_max:>13.1f} ")
print(f"{'Top-1 Accuracy ImageNet (reported)':<35} {'69.8%':>12} {'77.1%':>15}")
print("=" * 65)

# Perbandingan
print("\n📊 ANALISIS:")
param_ratio = resnet18_params / effnet_params
size_ratio = resnet18_size / effnet_size
flops_ratio = resnet18_flops / effnet_flops
latency_ratio = resnet18_avg / effnet_avg

print(f"  ResNet-18 punya {param_ratio:.1f}x lebih banyak parameter dari EfficientNet-B0")
print(f"  ResNet-18 punya {size_ratio:.1f}x ukuran model lebih besar")
print(f"  ResNet-18 punya {flops_ratio:.1f}x lebih banyak FLOPs")

if resnet18_avg < effnet_avg:
    print(f"  ResNet-18 {effnet_avg/resnet18_avg:.1f}x lebih CEPAT dari EfficientNet-B0")
else:
    print(f"  EfficientNet-B0 {resnet18_avg/effnet_avg:.1f}x lebih CEPAT dari ResNet-18")

print("\n✅ KESIMPULAN:")
print("  Untuk Mobile Device: EfficientNet-B0 lebih direkomendasikan")
print("  - Parameter lebih sedikit → ukuran app lebih kecil")
print("  - FLOPs lebih rendah → konsumsi baterai lebih efisien")
print("  - Akurasi LEBIH TINGGI (77.1% vs 69.8%) meski lebih ringan")
print("  - Dirancang khusus dengan NAS untuk mobile efficiency")

# ============================================================
# DEMO: TIMM untuk EfficientNet dengan features_only
# ============================================================
print("\n" + "-" * 60)
print("DEMO: Menggunakan EfficientNet-B0 sebagai backbone (TIMM)")
print("-" * 60)

backbone_timm = timm.create_model('efficientnet_b0', pretrained=True, features_only=True)
backbone_timm.eval()

dummy = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    feature_maps = backbone_timm(dummy)

print(f"Jumlah feature map stages: {len(feature_maps)}")
for i, fm in enumerate(feature_maps):
    print(f"  Stage {i}: shape = {list(fm.shape)}")

print("\n✅ Feature maps siap digunakan sebagai input ke Detection/Segmentation Head!")

# ============================================================
# DEMO: Modifikasi untuk backbone only (tanpa head)
# ============================================================
print("\n" + "-" * 60)
print("DEMO: Mengambil backbone dari ResNet-18 (hapus classification head)")
print("-" * 60)

backbone_resnet = nn.Sequential(*list(resnet18.children())[:-2])  # hapus avgpool + fc
backbone_resnet.eval()

with torch.no_grad():
    feat = backbone_resnet(dummy)
print(f"ResNet-18 backbone output shape: {list(feat.shape)}")
print("  (Batch=1, Channels=512, H=7, W=7)")
print("\n✅ Backbone siap digunakan sebagai feature extractor!")
