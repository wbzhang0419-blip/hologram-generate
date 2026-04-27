"""
Generate Digital Holograms using Angular Spectrum Method (ASM)
- Reads depth maps and amplitude maps
- Uses ASM for wave propagation
- Off-axis reference beam for carrier fringes

Wavelength: 633nm (He-Ne laser)
Pixel size: 10μm
Propagation distance: 50mm
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
import time
from PIL import Image


# ===================== Global Parameters =====================
WAVELENGTH = 633e-9       # 633 nm
N = 512                   # Resolution
dx = 10e-6                # Pixel size 10 μm
z = 50e-3                 # Propagation distance 50 mm

# Reference beam parameters (off-axis)
REF_THETA_X = 2.5         # x-tilt angle (degrees)
REF_THETA_Y = 1.5         # y-tilt angle (degrees)
REF_AMPLITUDE = 1.0       # Reference amplitude


def precompute_transfer_function(N, dx, wavelength, z):
    """Precompute ASM transfer function"""
    k = 2 * np.pi / wavelength
    fx = np.fft.fftfreq(N, dx)
    fy = np.fft.fftfreq(N, dx)
    FX, FY = np.meshgrid(fx, fy, indexing='ij')

    inside = k**2 - (2 * np.pi * FX)**2 - (2 * np.pi * FY)**2
    inside = np.maximum(inside, 0)
    H = np.exp(1j * z * np.sqrt(inside))
    return H


def precompute_reference_beam(N, dx, wavelength, theta_x, theta_y, amplitude):
    """Precompute reference beam field"""
    k = 2 * np.pi / wavelength
    x = np.arange(N) * dx
    y = np.arange(N) * dx
    X, Y = np.meshgrid(x, y, indexing='ij')

    theta_x_rad = np.deg2rad(theta_x)
    theta_y_rad = np.deg2rad(theta_y)

    R = amplitude * np.exp(1j * k * (
        np.sin(theta_x_rad) * X + np.sin(theta_y_rad) * Y
    ))
    return R


def angular_spectrum_fast(object_field, H):
    """ASM propagation using precomputed transfer function"""
    U_spectrum = np.fft.fft2(object_field)
    Uz_spectrum = U_spectrum * H
    Uz = np.fft.ifft2(Uz_spectrum)
    return Uz


def depth_to_object_field(amplitude, depth, wavelength):
    """Convert depth/amplitude to complex object field"""
    depth_m = depth * 1e-6
    phase = 2 * np.pi * depth_m / wavelength
    object_field = amplitude * np.exp(1j * phase)
    return object_field.astype(np.complex64)


def save_as_bmp(data, filepath):
    """Save as 8-bit BMP"""
    if np.iscomplexobj(data):
        data = np.abs(data)**2

    data_min, data_max = data.min(), data.max()
    if data_max > data_min:
        normalized = ((data - data_min) / (data_max - data_min) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(data, dtype=np.uint8)

    img = Image.fromarray(normalized, mode='L')
    img.save(filepath, format='BMP')


def main():
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '1000USAF')
    depth_dir = os.path.join(base_dir, '深度图')
    amplitude_dir = os.path.join(base_dir, '振幅图')
    hologram_dir = os.path.join(base_dir, '全息图_ASM')

    os.makedirs(hologram_dir, exist_ok=True)

    depth_files = sorted([f for f in os.listdir(depth_dir) if f.endswith('_depth.npy')])
    total = len(depth_files)

    print(f"[Batch] Found {total} images")
    print(f"[Params] N={N}, dx={dx*1e6:.1f}μm, λ={WAVELENGTH*1e9:.0f}nm, z={z*1e3:.1f}mm")
    print(f"[Ref] θx={REF_THETA_X}°, θy={REF_THETA_Y}°")
    print("[Precompute] Transfer function & reference beam ...")

    H = precompute_transfer_function(N, dx, WAVELENGTH, z)
    R = precompute_reference_beam(N, dx, WAVELENGTH, REF_THETA_X, REF_THETA_Y, REF_AMPLITUDE)

    print("[Start] Batch hologram generation ...\n")
    t_start = time.time()

    hologram_records = []

    for idx, depth_file in enumerate(depth_files):
        basename = depth_file.replace('_depth.npy', '')

        depth_path = os.path.join(depth_dir, f"{basename}_depth.npy")
        amplitude_path = os.path.join(amplitude_dir, f"{basename}_amplitude.npy")

        if not os.path.exists(depth_path) or not os.path.exists(amplitude_path):
            print(f"  Warning: {basename} data not found, skipping...")
            continue

        amplitude = np.load(amplitude_path)
        depth = np.load(depth_path)

        object_field = depth_to_object_field(amplitude, depth, WAVELENGTH)
        holo_plane_field = angular_spectrum_fast(object_field, H)
        complex_hologram = holo_plane_field + R
        hologram_intensity = np.abs(complex_hologram) ** 2

        hologram_npy_path = os.path.join(hologram_dir, f"{basename}_hologram.npy")
        hologram_bmp_path = os.path.join(hologram_dir, f"{basename}_hologram.bmp")

        np.save(hologram_npy_path, complex_hologram)
        save_as_bmp(hologram_intensity, hologram_bmp_path)

        hologram_records.append({
            '序号': idx + 1,
            '文件名': basename,
            '波长_nm': WAVELENGTH * 1e9,
            '传播距离_mm': z * 1e3,
            '像素尺寸_um': dx * 1e6,
            '参考光角度_x': REF_THETA_X,
            '参考光角度_y': REF_THETA_Y,
            '强度最小值': round(float(hologram_intensity.min()), 4),
            '强度最大值': round(float(hologram_intensity.max()), 4),
            '强度平均值': round(float(hologram_intensity.mean()), 4)
        })

        if (idx + 1) % 100 == 0:
            elapsed = time.time() - t_start
            avg_t = elapsed / (idx + 1)
            eta = avg_t * (total - idx - 1)
            print(f"  [{idx+1:04d}/{total}] {basename}  |  Elapsed: {elapsed:.1f}s  ETA: {eta:.1f}s")

    t_total = time.time() - t_start
    print(f"\n[Done] All {len(hologram_records)} holograms generated in {t_total:.1f}s")

    # Save CSV
    hologram_csv_path = os.path.join(base_dir, '全息图_ASM记录.csv')
    with open(hologram_csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        fieldnames = list(hologram_records[0].keys()) if hologram_records else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(hologram_records)
    print(f"[CSV] Hologram records saved: {hologram_csv_path}")

    # Generate preview
    print("\n[Preview] Generating visualization...")

    preview_count = min(10, len(hologram_records))
    fig, axes = plt.subplots(preview_count, 4, figsize=(16, 4*preview_count))

    if preview_count == 1:
        axes = axes.reshape(1, -1)

    for i in range(preview_count):
        basename = hologram_records[i]['文件名']

        amplitude = np.load(os.path.join(amplitude_dir, f"{basename}_amplitude.npy"))
        depth = np.load(os.path.join(depth_dir, f"{basename}_depth.npy"))
        complex_hologram = np.load(os.path.join(hologram_dir, f"{basename}_hologram.npy"))

        axes[i, 0].imshow(amplitude, cmap='gray')
        axes[i, 0].set_title(f'{basename} Amplitude')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(depth, cmap='viridis')
        axes[i, 1].set_title(f'{basename} Depth')
        axes[i, 1].axis('off')

        intensity = np.abs(complex_hologram)**2
        axes[i, 2].imshow(intensity, cmap='gray')
        axes[i, 2].set_title(f'{basename} Hologram')
        axes[i, 2].axis('off')

        fft_holo = np.fft.fftshift(np.fft.fft2(complex_hologram))
        fft_log = np.log(np.abs(fft_holo) + 1)
        axes[i, 3].imshow(fft_log, cmap='hot')
        axes[i, 3].set_title(f'{basename} FFT')
        axes[i, 3].axis('off')

    plt.tight_layout()
    preview_path = os.path.join(base_dir, '全息图_ASM预览.png')
    plt.savefig(preview_path, dpi=150, bbox_inches='tight')
    print(f"[Preview] Saved: {preview_path}")

    # Save documentation
    with open(os.path.join(base_dir, '全息图_ASM说明.txt'), 'w', encoding='utf-8') as f:
        f.write("Digital Hologram Description (ASM V2)\n")
        f.write("=" * 60 + "\n\n")
        f.write("Generation Method:\n")
        f.write(f"  - Algorithm: Angular Spectrum Method\n")
        f.write(f"  - Wavelength: {WAVELENGTH*1e9:.0f} nm (He-Ne laser)\n")
        f.write(f"  - Resolution: {N}x{N} pixels\n")
        f.write(f"  - Pixel size: {dx*1e6:.1f} μm\n")
        f.write(f"  - Propagation distance: {z*1e3:.1f} mm\n\n")

        f.write("Reference Beam:\n")
        f.write(f"  - x-tilt: {REF_THETA_X}°\n")
        f.write(f"  - y-tilt: {REF_THETA_Y}°\n")
        f.write(f"  - Amplitude: {REF_AMPLITUDE}\n\n")

        f.write("Object Field:\n")
        f.write("  - Phase = 2π × depth / λ\n")
        f.write("  - Complex = amplitude × exp(j × phase)\n")
        f.write("  - ASM propagation to hologram plane\n\n")

        f.write("Hologram:\n")
        f.write("  - Complex hologram: H = O + R\n")
        f.write("  - Intensity: I = |H|²\n\n")

        f.write("Output Format:\n")
        f.write("  - .npy: Complex hologram (complex64)\n")
        f.write("  - .bmp: Intensity image (8-bit grayscale)\n")

    print(f"[Doc] Saved: {os.path.join(base_dir, '全息图_ASM说明.txt')}")

    # Verify
    npy_count = len([f for f in os.listdir(hologram_dir) if f.endswith('.npy')])
    bmp_count = len([f for f in os.listdir(hologram_dir) if f.endswith('.bmp')])
    print(f"\n[Verify] .npy: {npy_count}, .bmp: {bmp_count}")
    if npy_count == len(hologram_records) and bmp_count == len(hologram_records):
        print("[Verify] File consistency OK.")
    else:
        print("[Warning] File count mismatch!")

    print("\n" + "=" * 60)
    print("All done!")


if __name__ == '__main__':
    main()
