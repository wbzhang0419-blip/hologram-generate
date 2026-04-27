"""
Generate USAF 1951 Resolution Target Dataset with Depth Maps
- 1000 images with random depth distributions
- Each image has unique pattern variations
Output: Depth maps and Amplitude maps
"""
import numpy as np
import matplotlib.pyplot as plt
import os
import csv
from PIL import Image


def generate_usaf_pattern(resolution=512, random_seed=None):
    """Generate randomized USAF 1951 resolution target pattern"""
    if random_seed is not None:
        np.random.seed(random_seed)

    amplitude = np.ones((resolution, resolution)) * 0.1
    base_depth = np.zeros((resolution, resolution))

    groups = list(range(6))
    elements = list(range(6))

    cell_w = resolution // 7
    cell_h = resolution // 7

    orientation_options = [
        ['vertical', 'horizontal', 'diagonal_right', 'vertical', 'horizontal', 'diagonal_left'],
        ['vertical', 'vertical', 'horizontal', 'horizontal', 'diagonal_right', 'diagonal_left'],
        ['horizontal', 'vertical', 'diagonal_left', 'horizontal', 'vertical', 'diagonal_right'],
        ['diagonal_right', 'diagonal_left', 'vertical', 'horizontal', 'vertical', 'horizontal'],
        ['vertical', 'horizontal', 'vertical', 'horizontal', 'vertical', 'horizontal'],
    ]
    orientations = orientation_options[np.random.randint(0, len(orientation_options))]

    group_depths = np.sort(np.random.uniform(0, 600, 6))
    stripe_depth_diff = np.random.uniform(20, 100)

    for g_idx, group in enumerate(groups):
        group_base_depth = group_depths[g_idx]

        for e_idx, element in enumerate(elements):
            freq = 2 ** (group + element / 6)
            period_noise = np.random.uniform(0.8, 1.2)
            period = max(2, int(20 / freq * period_noise))

            offset_x = np.random.randint(-5, 6)
            offset_y = np.random.randint(-5, 6)
            x0 = (e_idx + 1) * cell_w - cell_w // 2 + offset_x
            y0 = (g_idx + 1) * cell_h - cell_h // 2 + offset_y

            size_noise = np.random.uniform(0.85, 0.95)
            size = int((cell_w - 10) * size_noise)

            x_start = max(0, x0 - size // 2)
            x_end = min(resolution, x0 + size // 2)
            y_start = max(0, y0 - size // 2)
            y_end = min(resolution, y0 + size // 2)

            orientation = orientations[e_idx]

            for y in range(y_start, y_end):
                for x in range(x_start, x_end):
                    if orientation == 'vertical':
                        pattern_val = ((x - x_start) // period) % 2
                    elif orientation == 'horizontal':
                        pattern_val = ((y - y_start) // period) % 2
                    elif orientation == 'diagonal_right':
                        pattern_val = ((x - x_start + y - y_start) // period) % 2
                    else:
                        pattern_val = ((x - x_start - y + y_start) // period) % 2

                    if pattern_val == 0:
                        amplitude[y, x] = 0.95
                        base_depth[y, x] = group_base_depth + stripe_depth_diff
                    else:
                        amplitude[y, x] = 0.05
                        base_depth[y, x] = group_base_depth

    return amplitude, base_depth


def save_as_bmp(data, filepath):
    """Save as 8-bit BMP"""
    data_min, data_max = data.min(), data.max()
    if data_max > data_min:
        normalized = ((data - data_min) / (data_max - data_min) * 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(data, dtype=np.uint8)

    img = Image.fromarray(normalized, mode='L')
    img.save(filepath, format='BMP')


def main():
    resolution = 512
    num_images = 1000
    depth_range = (0, 1000)

    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '1000USAF')
    depth_dir = os.path.join(base_dir, '深度图')
    amplitude_dir = os.path.join(base_dir, '振幅图')

    os.makedirs(depth_dir, exist_ok=True)
    os.makedirs(amplitude_dir, exist_ok=True)

    print(f"Generating {num_images} USAF resolution target images...")
    print(f"Resolution: {resolution}x{resolution}")
    print(f"Depth range: {depth_range[0]}-{depth_range[1]} μm (random)")

    depth_records = []

    for i in range(num_images):
        depth_offset = np.random.uniform(depth_range[0], depth_range[1])
        amplitude_map, base_depth = generate_usaf_pattern(resolution, random_seed=i)
        depth_map = base_depth + depth_offset

        filename_base = f"USAF_{i+1:04d}"

        np.save(os.path.join(depth_dir, f"{filename_base}_depth.npy"), depth_map)
        save_as_bmp(depth_map, os.path.join(depth_dir, f"{filename_base}_depth.bmp"))

        np.save(os.path.join(amplitude_dir, f"{filename_base}_amplitude.npy"), amplitude_map)
        save_as_bmp(amplitude_map, os.path.join(amplitude_dir, f"{filename_base}_amplitude.bmp"))

        depth_records.append({
            '序号': i + 1,
            '文件名': filename_base,
            '深度偏移_um': round(depth_offset, 2),
            '最小深度_um': round(float(depth_map.min()), 2),
            '最大深度_um': round(float(depth_map.max()), 2),
            '深度范围_um': round(float(depth_map.max() - depth_map.min()), 2)
        })

        if (i + 1) % 100 == 0:
            print(f"Progress: {i+1}/{num_images}")

    # Save CSV
    with open(os.path.join(base_dir, '深度分布记录.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        fieldnames = list(depth_records[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(depth_records)

    print(f"\nDone! Generated {num_images} images.")
    print(f"Output directory: {base_dir}")


if __name__ == '__main__':
    main()
