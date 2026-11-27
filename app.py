"""
Image Processing Demo - Streamlit app
Run with:  streamlit run app.py
"""
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

import operations as ops

st.set_page_config(page_title="Image Processing Demo", page_icon="🖼️", layout="wide")

MAX_WIDTH = 800


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def load_image(uploaded):
    """Return an RGB uint8 numpy array (resized if very large)."""
    if uploaded is None:
        return ops.sample_image()
    pil = Image.open(uploaded)
    pil = ImageOps.exif_transpose(pil).convert("RGB")
    if pil.width > MAX_WIDTH:
        ratio = MAX_WIDTH / pil.width
        pil = pil.resize((MAX_WIDTH, int(pil.height * ratio)))
    return np.array(pil)


def show(original, result, title, key):
    """Show original and result side by side with a download button."""
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Original**")
        st.image(original, use_container_width=True)
    with c2:
        st.markdown(f"**{title}**")
        st.image(result, use_container_width=True, clamp=True)
    st.download_button("⬇️ Download result", ops.to_png_bytes(result),
                       file_name=f"{key}.png", mime="image/png", key=f"dl_{key}")


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("🖼️ Image Processing")
uploaded = st.sidebar.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "webp"])
if uploaded is None:
    st.sidebar.info("No image uploaded - using the built-in sample image.")
img = load_image(uploaded)
h, w = img.shape[:2]
st.sidebar.write(f"**Size:** {w} x {h} px")
st.sidebar.write("**Channels:** 3 (RGB)")
st.sidebar.caption("Built with Python, OpenCV, NumPy and Streamlit.")

# --------------------------------------------------------------------------
# Main page
# --------------------------------------------------------------------------
st.title("Image Processing - Interactive Demo")
st.caption("Pick a tab, move the sliders and watch the image change in real time.")

tabs = st.tabs([
    "1. Basic", "2. Filtering", "3. Edges", "4. Histogram", "5. Threshold & Morphology",
    "6. Transform", "7. Noise", "8. Frequency", "9. Segmentation",
])

# ---- 1. Basic ------------------------------------------------------------
with tabs[0]:
    st.header("Basic Point Operations")
    op = st.selectbox("Operation", ["Grayscale", "Negative", "Brightness / Contrast",
                                    "Gamma Correction", "Sepia"], key="basic_op")
    if op == "Grayscale":
        res = ops.grayscale(img)
    elif op == "Negative":
        res = ops.negative(img)
    elif op == "Brightness / Contrast":
        contrast = st.slider("Contrast", 0.1, 3.0, 1.0, 0.1, key="basic_contrast")
        bright = st.slider("Brightness", -100, 100, 0, key="basic_bright")
        res = ops.brightness_contrast(img, contrast, bright)
    elif op == "Gamma Correction":
        gamma = st.slider("Gamma", 0.1, 3.0, 1.0, 0.1, key="basic_gamma")
        res = ops.gamma_correction(img, gamma)
    else:
        res = ops.sepia(img)
    show(img, res, op, "basic")

# ---- 2. Filtering ---------------------------------------------------------
with tabs[1]:
    st.header("Spatial Filtering")
    op = st.selectbox("Filter", ["Box Blur", "Gaussian Blur", "Median Blur",
                                 "Bilateral Filter", "Sharpen", "Unsharp Mask"], key="filt_op")
    if op in ("Box Blur", "Gaussian Blur", "Median Blur"):
        k = st.slider("Kernel size", 3, 31, 5, step=2, key="filt_k")
        fn = {"Box Blur": ops.box_blur, "Gaussian Blur": ops.gaussian_blur,
              "Median Blur": ops.median_blur}[op]
        res = fn(img, k)
    elif op == "Bilateral Filter":
        d = st.slider("Diameter", 3, 15, 9, key="filt_d")
        s = st.slider("Sigma (colour & space)", 10, 200, 75, key="filt_s")
        res = ops.bilateral(img, d, s)
    elif op == "Sharpen":
        res = ops.sharpen(img)
    else:
        k = st.slider("Blur kernel", 3, 21, 5, step=2, key="filt_uk")
        amt = st.slider("Amount", 0.0, 3.0, 1.5, 0.1, key="filt_ua")
        res = ops.unsharp_mask(img, k, amt)
    show(img, res, op, "filter")

# ---- 3. Edges -------------------------------------------------------------
with tabs[2]:
    st.header("Edge Detection")
    op = st.selectbox("Method", ["Sobel", "Prewitt", "Laplacian", "Canny"], key="edge_op")
    if op == "Sobel":
        res = ops.sobel(img)
    elif op == "Prewitt":
        res = ops.prewitt(img)
    elif op == "Laplacian":
        res = ops.laplacian(img)
    else:
        t1 = st.slider("Lower threshold", 0, 255, 100, key="edge_t1")
        t2 = st.slider("Upper threshold", 0, 255, 200, key="edge_t2")
        res = ops.canny(img, t1, t2)
    show(img, res, f"{op} edges", "edges")

# ---- 4. Histogram ---------------------------------------------------------
with tabs[3]:
    st.header("Histogram Analysis & Enhancement")
    op = st.radio("Enhancement", ["Histogram Equalization", "CLAHE"], horizontal=True, key="hist_op")
    if op == "Histogram Equalization":
        res = ops.hist_equalize(img)
    else:
        clip = st.slider("Clip limit", 1.0, 10.0, 2.0, 0.5, key="hist_clip")
        grid = st.slider("Tile grid size", 2, 16, 8, key="hist_grid")
        res = ops.clahe(img, clip, grid)
    show(img, res, op, "histogram")
    c1, c2 = st.columns(2)
    c1.pyplot(ops.histogram_figure(img, "Original histogram"))
    c2.pyplot(ops.histogram_figure(res, "Enhanced histogram"))

# ---- 5. Threshold & Morphology -------------------------------------------
with tabs[4]:
    st.header("Thresholding & Morphological Operations")
    method = st.selectbox("Threshold method", ["Global", "Otsu", "Adaptive"], key="th_method")
    val = 127
    if method == "Global":
        val = st.slider("Threshold value", 0, 255, 127, key="th_val")
    binary = ops.threshold(img, method, val)

    c1, c2, c3 = st.columns(3)
    mop = c1.selectbox("Morphology", ["Erosion", "Dilation", "Opening", "Closing", "Gradient"], key="m_op")
    shape = c2.selectbox("Kernel shape", ["Rectangle", "Ellipse", "Cross"], key="m_shape")
    mk = c3.slider("Kernel size", 3, 21, 3, step=2, key="m_k")
    it = st.slider("Iterations", 1, 5, 1, key="m_it")
    morph = ops.morphology(binary, mop, mk, it, shape)

    a, b, c = st.columns(3)
    a.markdown("**Original**")
    a.image(img, use_container_width=True)
    b.markdown(f"**Binary ({method})**")
    b.image(binary, use_container_width=True, clamp=True)
    c.markdown(f"**{mop}**")
    c.image(morph, use_container_width=True, clamp=True)
    st.download_button("⬇️ Download result", ops.to_png_bytes(morph),
                       file_name="morphology.png", mime="image/png", key="dl_morph")

# ---- 6. Transform ---------------------------------------------------------
with tabs[5]:
    st.header("Geometric Transformations")
    c1, c2, c3 = st.columns(3)
    angle = c1.slider("Rotation (degrees)", -180, 180, 0, key="tr_angle")
    fmode = c2.selectbox("Flip", ["None", "Horizontal", "Vertical", "Both"], key="tr_flip")
    fac = c3.slider("Scale", 0.2, 2.0, 1.0, 0.1, key="tr_scale")
    res = ops.scale(ops.flip(ops.rotate(img, angle), fmode), fac)
    show(img, res, f"Transformed ({res.shape[1]} x {res.shape[0]})", "transform")

# ---- 7. Noise -------------------------------------------------------------
with tabs[6]:
    st.header("Noise Models & Image Restoration")
    c1, c2, c3 = st.columns(3)
    ntype = c1.selectbox("Noise type", ["Gaussian", "Salt & Pepper"], key="n_type")
    if ntype == "Gaussian":
        amount = c2.slider("Sigma", 5, 80, 25, key="n_sigma")
    else:
        amount = c2.slider("Density", 0.01, 0.30, 0.05, 0.01, key="n_density")
    dn = c3.selectbox("Denoise with", ["Gaussian Blur", "Median Blur", "Bilateral Filter"], key="n_dn")

    seed = st.number_input("Random seed", 0, 9999, 42, key="n_seed")
    np.random.seed(int(seed))
    noisy = ops.add_gaussian_noise(img, amount) if ntype == "Gaussian" else ops.add_salt_pepper(img, amount)
    if dn == "Gaussian Blur":
        restored = ops.gaussian_blur(noisy, 5)
    elif dn == "Median Blur":
        restored = ops.median_blur(noisy, 5)
    else:
        restored = ops.bilateral(noisy, 9, 75)

    a, b, c = st.columns(3)
    a.markdown("**Original**")
    a.image(img, use_container_width=True)
    b.markdown(f"**Noisy** (PSNR {ops.psnr(img, noisy):.2f} dB)")
    b.image(noisy, use_container_width=True)
    c.markdown(f"**Restored** (PSNR {ops.psnr(img, restored):.2f} dB)")
    c.image(restored, use_container_width=True)
    st.caption("Higher PSNR = closer to the original image. "
               "Tip: Median filter works best for salt & pepper noise.")

# ---- 8. Frequency ---------------------------------------------------------
with tabs[7]:
    st.header("Frequency Domain (Fourier Transform)")
    c1, c2 = st.columns(2)
    kind = c1.radio("Filter type", ["Low-pass", "High-pass"], horizontal=True, key="f_kind")
    radius = c2.slider("Cut-off radius", 5, 200, 40, key="f_radius")
    out, mask = ops.fft_filter(img, kind, radius)

    a, b, c, d = st.columns(4)
    a.markdown("**Grayscale**")
    a.image(ops.to_gray(img), use_container_width=True)
    b.markdown("**FFT magnitude spectrum**")
    b.image(ops.fft_spectrum(img), use_container_width=True)
    c.markdown("**Filter mask**")
    c.image(mask, use_container_width=True)
    d.markdown(f"**{kind} result**")
    d.image(out, use_container_width=True)
    st.caption("Low-pass keeps smooth areas (blurs). High-pass keeps edges and fine detail.")

# ---- 9. Segmentation ------------------------------------------------------
with tabs[8]:
    st.header("Segmentation - K-means Colour Clustering")
    k = st.slider("Number of clusters (K)", 2, 10, 4, key="seg_k")
    res = ops.kmeans_segment(img, k)
    show(img, res, f"K-means (K={k})", "segmentation")

st.divider()
st.caption("Image Processing Mini Project - Demo")
