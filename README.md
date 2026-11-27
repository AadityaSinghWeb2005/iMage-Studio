# Image Processing Demo (Python + Streamlit)

An interactive demo showing core Image Processing concepts.

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
(or double-click `run.bat` on Windows / `bash run.sh` on Linux/Mac)

## Features (one tab each)
1. **Basic Operations** - grayscale, negative, brightness/contrast, gamma, sepia
2. **Filtering** - box, Gaussian, median, bilateral, sharpen, unsharp mask
3. **Edge Detection** - Sobel, Prewitt, Laplacian, Canny
4. **Histogram** - histogram plot, equalization, CLAHE
5. **Thresholding & Morphology** - global/Otsu/adaptive, erosion, dilation, opening, closing, gradient
6. **Transformations** - rotate, flip, scale
7. **Noise & Restoration** - Gaussian / salt-and-pepper noise, denoising, PSNR
8. **Frequency Domain** - FFT spectrum, low-pass / high-pass filters
9. **Segmentation** - K-means colour clustering

Upload your own image from the sidebar, or use the built-in sample image.

## Files
- `app.py` - Streamlit user interface
- `operations.py` - all image processing functions
