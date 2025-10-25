# Face Mask Processor

A comprehensive GUI application for processing face images with professional-grade filtering, normalization, and masking capabilities. Perfect for psychology experiments, vision research, and standardizing face stimulus sets.

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.7+-green.svg)
![License](https://img.shields.io/badge/license-MIT-orange.svg)

---

## ✨ Features

### 🖼️ **Image Processing Pipeline**
- **Resize Images** - Standardize dimensions across your image set
- **Greyscale Conversion** - Convert to luminance/alpha mode
- **Contrast Normalization** - Match RMS contrast across all images
- **Histogram Equalization** - Alternative contrast enhancement (Standard or CLAHE)
- **Luminance Normalization** - Match mean luminance across images
- **Spatial Frequency Filtering** - FFT-based low-pass, high-pass, or band-pass filters
- **Oval Masking** - Apply customizable blurred oval masks
- **CSV Export** - Generate luminance and contrast statistics

### 🎯 **User-Friendly Interface**
- Real-time image preview with before/after comparison
- Browse through your image set with navigation buttons
- Scrollable options panel with clear controls
- Timestamp tracking for loaded and preview images
- Progress tracking during batch processing
- Input validation with helpful error messages

### 🔬 **Research-Grade Quality**
- Industry-standard algorithms (RMS contrast, CLAHE, FFT filtering)
- Precise numerical control over all parameters
- Batch processing maintains consistency across entire image sets
- Generates detailed CSV output for analysis

---

## 📋 Requirements

- **Python 3.7 or higher**
- **Operating System**: Windows, macOS, or Linux
- **Dependencies** (automatically installed):
  - Pillow >= 10.0.0 (image processing)
  - numpy >= 1.24.0 (numerical operations)
  - opencv-python >= 4.8.0 (histogram equalization)

---

## 🚀 Installation

### Step 1: Clone or Download

Download the project files:
```
face-mask-processor/
├── face_mask_processor.py
├── requirements.txt
└── README.md
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
.\venv\Scripts\activate
```

**macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

That's it! You're ready to go.

---

## 🎮 Usage

### Starting the Application

**Windows:**
```bash
python face_mask_processor.py
```

**macOS/Linux:**
```bash
python3 face_mask_processor.py
```

### Quick Start Guide

1. **Select Source Directory** - Click "Browse..." to choose the folder containing your PNG images
2. **Select Output Directory** - Choose where to save processed images
3. **Configure Processing Options** - Check/uncheck desired filters and adjust parameters
4. **Preview Changes** - Click "Preview Changes" to see results on the current image
5. **Process All Images** - Click "Process All Images" to batch process your entire set

### Navigation

- Use **Previous/Next** buttons to browse through your image set
- The preview updates automatically when you load a new image
- Timestamps show when images were loaded vs. when previews were generated

---

## 📖 Processing Options Guide

### 1. **Resize Image** ✅ *Enabled by default*
Standardizes image dimensions across your set.

**Parameters:**
- Width (pixels)
- Height (pixels)

**Use Case:** Ensure all stimuli are the same size for consistent presentation.

---

### 2. **Convert to Greyscale** ✅ *Enabled by default*
Converts images to luminance/alpha mode.

**Required for:** Contrast normalization, histogram equalization, luminance normalization, and frequency filtering.

**Use Case:** Remove color information when luminance is the only relevant dimension.

---

### 3. **Normalize Contrast** ✅ *Enabled by default*
Matches RMS (Root Mean Square) contrast across all images.

**How it works:** Calculates the mean RMS contrast across your image set, then scales each image to match that target.

**Use Case:** Eliminate contrast as a confounding variable in experiments.

**Note:** Mutually exclusive with Histogram Equalization.

---

### 4. **Normalize Luminance** ❌ *Disabled by default*
Matches mean luminance across all images.

**Modes:**
- **Auto**: Calculates mean luminance across all images
- **Manual**: Set specific target (0-255)

**Use Case:** Control for brightness differences between faces.

---

### 5. **Histogram Equalization** ❌ *Disabled by default*
Alternative contrast enhancement method that spreads intensity values across the full range.

**Methods:**
- **Standard**: Classic histogram equalization
- **CLAHE**: Contrast Limited Adaptive Histogram Equalization
  - Clip Limit (default: 2.0) - prevents over-amplification
  - Tile Size (default: 8) - grid size for local enhancement

**Use Case:** CLAHE is particularly effective for face images, preventing over-enhancement in bright/dark regions.

**Note:** Mutually exclusive with Contrast Normalization. Enabling this will disable contrast normalization.

---

### 6. **Apply Frequency Filter** ❌ *Disabled by default*
FFT-based spatial frequency filtering.

**Filter Types:**
- **Low-pass**: Smooths/blurs images (removes high frequencies)
- **High-pass**: Enhances edges (removes low frequencies)
- **Band-pass**: Keeps specific frequency range

**Parameters:**
- Low Cutoff (cycles per image)
- High Cutoff (cycles per image) - only for band-pass

**Use Case:** Control spatial frequency content for vision research. Test whether high-level face recognition depends on specific frequency ranges.

---

### 7. **Apply Oval Mask** ✅ *Enabled by default*
Creates an oval mask with blurred edges, fading to transparent.

**Parameters:**
- Mask Width (pixels)
- Mask Height (pixels)
- Blur Radius (pixels)

**Use Case:** Remove background information and focus on central face region. The Gaussian blur creates natural-looking fade.

---

### 8. **Output Luminance & Contrast CSV** ✅ *Enabled by default*
Generates `face_stats.csv` with statistics for each processed image.

**CSV Columns:**
- `filename` - Image filename
- `mean_luminance` - Average luminance (0-255)
- `rms_contrast` - Root Mean Square contrast

**Use Case:** Document the characteristics of your stimulus set. Verify that normalization worked as expected.

---

## 🔧 Processing Order

The application processes images in the following order:

```
1. Resize (if enabled)
   ↓
2. Convert to Greyscale (if enabled)
   ↓
3. EITHER:
   • Normalize Contrast, OR
   • Histogram Equalization
   ↓
4. Normalize Luminance (if enabled)
   ↓
5. Apply Frequency Filter (if enabled)
   ↓
6. Apply Oval Mask (if enabled)
   ↓
7. Generate CSV Stats (if enabled)
```

**Why this order?** 
- Resizing first ensures consistent dimensions for all subsequent operations
- Greyscale conversion precedes all luminance-based operations
- Contrast/histogram equalization before luminance normalization prevents interference
- Frequency filtering after contrast normalization maintains proper scaling
- Masking last prevents edge effects from affecting normalization calculations

---

## 💡 Tips & Best Practices

### For Psychology Experiments
- ✅ Enable **Contrast Normalization** and **Luminance Normalization** to eliminate low-level confounds
- ✅ Use **Oval Mask** to remove distracting background elements
- ✅ Always generate **CSV output** to document your stimulus characteristics

### For Vision Research
- 🔬 Use **Frequency Filtering** to test spatial frequency dependencies
- 🔬 Try **CLAHE** instead of standard contrast normalization for more natural-looking faces
- 🔬 Disable masking if testing peripheral vision or whole-scene processing

### For Best Results
- 🎯 Use **Preview** liberally to check results before batch processing
- 🎯 Process images in multiple passes if needed (e.g., first normalize, then filter, then mask)
- 🎯 Keep backup copies of original images
- 🎯 Check CSV output to verify normalization worked as expected

---

## 📊 Example Workflows

### Workflow 1: Basic Face Stimulus Set
**Goal:** Standard greyscale faces with matched contrast and luminance

```
✅ Resize Image (256 × 439 px)
✅ Convert to Greyscale
✅ Normalize Contrast
✅ Normalize Luminance (Auto)
✅ Apply Oval Mask (200 × 380 px, blur: 30)
✅ Output CSV
```

### Workflow 2: High-Pass Filtered Faces
**Goal:** Test recognition with only edge information

```
✅ Resize Image (256 × 439 px)
✅ Convert to Greyscale
❌ Normalize Contrast (skip for pure frequency manipulation)
✅ Apply Frequency Filter (high-pass, cutoff: 20 cycles)
✅ Apply Oval Mask
✅ Output CSV
```

### Workflow 3: CLAHE-Enhanced Faces
**Goal:** Natural-looking faces with enhanced local contrast

```
✅ Resize Image (256 × 439 px)
✅ Convert to Greyscale
✅ Histogram Equalization (CLAHE, clip: 2.0, tile: 8)
✅ Normalize Luminance (Auto)
✅ Apply Oval Mask
✅ Output CSV
```

---

## 🐛 Troubleshooting

### Images not loading?
- ✓ Ensure images are in **PNG format**
- ✓ Check that the source directory path is correct
- ✓ Verify images aren't corrupted

### Preview button disabled?
- ✓ Make sure you've selected both source and output directories
- ✓ Ensure there are PNG files in the source directory

### Warning: "Requires greyscale mode"?
- ✓ Enable the **"Convert to Greyscale"** checkbox
- ✓ Greyscale is required for: contrast normalization, histogram equalization, luminance normalization, and frequency filtering

### Processing is slow?
- ✓ This is normal for large image sets or complex filtering
- ✓ Progress bar shows current status
- ✓ Frequency filtering is computationally intensive

### Results don't look right?
- ✓ Use **Preview** to check settings on a single image first
- ✓ Verify your parameter values are appropriate for your image dimensions
- ✓ Check the CSV output to see actual luminance/contrast values

---

## 📚 Technical Details

### Algorithms

**RMS Contrast Calculation:**
```
RMS_contrast = sqrt(mean((L - mean(L))²))
```
where L is luminance

**CLAHE:**
Contrast Limited Adaptive Histogram Equalization divides the image into tiles and applies histogram equalization locally, with a clip limit to prevent over-enhancement.

**FFT Filtering:**
Applies 2D Fast Fourier Transform, multiplies by frequency mask in frequency domain, then inverse FFT back to spatial domain.

### File Format
- **Input:** PNG images with or without transparency
- **Output:** PNG images preserving alpha channel
- **Internal Processing:** 
  - RGBA mode for color/masked images
  - LA mode for greyscale operations

### Performance
- Preview: Near-instant for single image
- Batch Processing: ~0.5-2 seconds per image (varies with filters and image size)
- Memory: Processes one image at a time, memory-efficient for large sets

---

## 🤝 Contributing

This is a research tool designed for face stimulus processing. If you have suggestions or find bugs, please:

1. Document the issue with screenshots if possible
2. Include your processing settings and image specifications
3. Describe expected vs. actual behavior

---

## 📄 License

MIT License - feel free to use, modify, and distribute for research or commercial purposes.

---

## 🙏 Acknowledgments

Built with:
- **PIL/Pillow** - Image processing foundation
- **NumPy** - Numerical operations and FFT
- **OpenCV** - Advanced histogram equalization (CLAHE)
- **tkinter** - Cross-platform GUI

Inspired by common needs in psychology and vision research for standardized face stimulus processing.

---

## 📞 Support

For questions about using this tool in your research, please ensure you:
- Have the latest version
- Have all dependencies installed correctly
- Check this README for relevant documentation

---

**Happy processing! 🎉**

*Created for researchers who need precise, reproducible control over face stimulus characteristics.*
