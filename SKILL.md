---
name: hologram-generator
description: |
  Generate digital holograms using the Angular Spectrum Method (ASM).
  
  This skill creates:
  1. USAF 1951 resolution target datasets with depth maps and amplitude maps
  2. Digital holograms using ASM propagation with off-axis reference beam
  
  Use this skill whenever the user wants to:
  - Generate USAF resolution target images with different depth distributions
  - Create digital holograms from depth/amplitude images
  - Simulate laser holography with specific wavelengths (e.g., 633nm He-Ne laser)
  - Generate holographic datasets for training/testing holographic reconstruction algorithms
  - Create holograms using angular spectrum method or ASM
  - Simulate off-axis digital holography with carrier fringes
  
  Keywords: hologram, ASM, angular spectrum, USAF resolution target, depth map, 
  holographic simulation, laser holography, 633nm, He-Ne, interference pattern
---

# Hologram Generator Skill

This skill generates digital holograms using the Angular Spectrum Method (ASM) with off-axis reference beam configuration.

## Capabilities

1. **USAF 1951 Resolution Target Generation**
   - Generate 1000 images with random depth distributions (0-1000 μm)
   - Each image has unique pattern variations (stripe orientations, frequencies)
   - Output: Depth maps (.npy + .bmp) and Amplitude maps (.npy + .bmp)

2. **Digital Hologram Generation**
   - Uses Angular Spectrum Method for wave propagation
   - Off-axis reference beam with configurable angles
   - Simulates real holographic recording with carrier fringes
   - Output: Complex holograms (.npy) and intensity images (.bmp)

## Workflow

### Step 1: Generate USAF Dataset

Run the dataset generation script:

```bash
python generate_usaf_dataset.py
```

**Outputs:**
- `1000USAF/深度图/` - 1000 depth maps (.npy + .bmp)
- `1000USAF/振幅图/` - 1000 amplitude maps (.npy + .bmp)
- `1000USAF/深度分布记录.csv` - Depth distribution records

**Parameters (configurable in script):**
- Resolution: 512×512 pixels
- Depth range: 0-1000 μm (random)
- Pattern: 6 groups × 6 elements with random orientations

### Step 2: Generate Holograms

Run the hologram generation script:

```bash
python generate_hologram_asm.py
```

**Outputs:**
- `1000USAF/全息图_ASM/` - 1000 complex holograms (.npy + .bmp)
- `1000USAF/全息图_ASM记录.csv` - Hologram metadata
- `1000USAF/全息图_ASM预览.png` - Preview of first 10 images

**Default Parameters:**
- Wavelength: 633 nm (He-Ne laser)
- Pixel size: 10 μm
- Propagation distance: 50 mm
- Reference beam angles: θx = 2.5°, θy = 1.5°

## Physics Model

### Object Field Generation
```
Object(x,y) = Amplitude(x,y) × exp[j × 2π × Depth(x,y) / λ]
```

### Angular Spectrum Propagation
```
H(fx, fy) = exp[j × z × √(k² - (2πfx)² - (2πfy)²)]
U(z) = IFFT[ FFT[U(0)] × H ]
```

### Hologram Recording
```
Reference: R(x,y) = exp[j × k × (x×sin(θx) + y×sin(θy))]
Hologram: H = U_propagated + R
Intensity: I = |H|²
```

## File Formats

### Depth Maps
- `.npy`: NumPy float64 array, depth values in micrometers
- `.bmp`: 8-bit grayscale visualization

### Amplitude Maps
- `.npy`: NumPy float64 array, amplitude values 0.0-1.0
- `.bmp`: 8-bit grayscale visualization

### Holograms
- `.npy`: NumPy complex64 array, complex hologram field
- `.bmp`: 8-bit grayscale intensity image

## Usage for Digital Reconstruction

The complex hologram (`.npy` files) can be used for digital reconstruction:

```python
import numpy as np

# Load complex hologram
hologram = np.load('USAF_0001_hologram.npy')

# FFT shows three diffraction orders
fft_holo = np.fft.fftshift(np.fft.fft2(hologram))

# Filter +1 order and propagate back to reconstruct object
```

## Customization

### Modify Dataset Parameters
Edit `generate_usaf_dataset.py`:
- `num_images`: Number of images to generate
- `resolution`: Image resolution
- `depth_range`: Depth range in micrometers

### Modify Hologram Parameters
Edit `generate_hologram_asm.py`:
- `WAVELENGTH`: Laser wavelength
- `dx, dy`: Pixel size
- `z`: Propagation distance
- `REF_THETA_X, REF_THETA_Y`: Reference beam angles

## Dependencies

- numpy
- matplotlib
- Pillow (PIL)

Install with:
```bash
pip install numpy matplotlib pillow
```
