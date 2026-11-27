"""
operations.py
All image processing functions used by the Streamlit demo.
Convention: colour images are RGB uint8 numpy arrays (H, W, 3);
grayscale / binary images are uint8 arrays (H, W).
"""
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def to_gray(img):
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def to_png_bytes(img):
    """Encode an image (RGB or gray) to PNG bytes for download."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def odd(k):
    k = int(k)
    return k if k % 2 == 1 else k + 1


def sample_image():
    """Generate a colourful synthetic sample image (no files needed)."""
    h, w = 420, 640
    x = np.linspace(0, 255, w, dtype=np.uint8)
    y = np.linspace(0, 255, h, dtype=np.uint8)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = x[None, :]
    img[:, :, 1] = y[:, None]
    img[:, :, 2] = 180
    cv2.circle(img, (160, 200), 90, (255, 220, 40), -1)
    cv2.circle(img, (160, 200), 90, (20, 20, 20), 4)
    cv2.rectangle(img, (320, 90), (560, 300), (30, 160, 90), -1)
    cv2.rectangle(img, (320, 90), (560, 300), (255, 255, 255), 5)
    pts = np.array([[440, 320], [520, 400], [360, 400]], np.int32)
    cv2.fillPoly(img, [pts], (200, 40, 60))
    cv2.putText(img, "IMAGE PROCESSING", (90, 60), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.line(img, (20, 380), (300, 330), (0, 0, 0), 3)
    return img


# --------------------------------------------------------------------------
# 1. Basic operations
# --------------------------------------------------------------------------
def grayscale(img):
    return to_gray(img)


def negative(img):
    return 255 - img


def brightness_contrast(img, contrast=1.0, brightness=0):
    return cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)


def gamma_correction(img, gamma=1.0):
    table = ((np.arange(256) / 255.0) ** (1.0 / gamma) * 255).astype(np.uint8)
    return cv2.LUT(img, table)


def sepia(img):
    m = np.array([[0.393, 0.769, 0.189],
                  [0.349, 0.686, 0.168],
                  [0.272, 0.534, 0.131]], dtype=np.float32)
    out = cv2.transform(img.astype(np.float32), m)
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 2. Filtering
# --------------------------------------------------------------------------
def box_blur(img, k):
    k = odd(k)
    return cv2.blur(img, (k, k))


def gaussian_blur(img, k):
    k = odd(k)
    return cv2.GaussianBlur(img, (k, k), 0)


def median_blur(img, k):
    k = odd(k)
    return cv2.medianBlur(img, k)


def bilateral(img, d=9, sigma=75):
    return cv2.bilateralFilter(img, int(d), float(sigma), float(sigma))


def sharpen(img):
    kernel = np.array([[0, -1, 0],
                       [-1, 5, -1],
                       [0, -1, 0]], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def unsharp_mask(img, k=5, amount=1.5):
    k = odd(k)
    blur = cv2.GaussianBlur(img, (k, k), 0)
    return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


# --------------------------------------------------------------------------
# 3. Edge detection
# --------------------------------------------------------------------------
def sobel(img):
    g = to_gray(img)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def prewitt(img):
    g = to_gray(img).astype(np.float32)
    kx = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 1, 1], [0, 0, 0], [-1, -1, -1]], dtype=np.float32)
    gx = cv2.filter2D(g, -1, kx)
    gy = cv2.filter2D(g, -1, ky)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def laplacian(img):
    g = cv2.GaussianBlur(to_gray(img), (3, 3), 0)
    return cv2.convertScaleAbs(cv2.Laplacian(g, cv2.CV_64F))


def canny(img, t1=100, t2=200):
    g = cv2.GaussianBlur(to_gray(img), (5, 5), 0)
    return cv2.Canny(g, int(t1), int(t2))


# --------------------------------------------------------------------------
# 4. Histogram
# --------------------------------------------------------------------------
def histogram_figure(img, title="Histogram"):
    fig, ax = plt.subplots(figsize=(5, 3))
    if img.ndim == 2:
        h = cv2.calcHist([img], [0], None, [256], [0, 256])
        ax.plot(h, color="black")
        ax.fill_between(range(256), h.ravel(), color="gray", alpha=0.4)
    else:
        for i, c in enumerate(("red", "green", "blue")):
            h = cv2.calcHist([img], [i], None, [256], [0, 256])
            ax.plot(h, color=c)
    ax.set_xlim(0, 255)
    ax.set_title(title)
    ax.set_xlabel("Intensity")
    ax.set_ylabel("Pixels")
    fig.tight_layout()
    return fig


def hist_equalize(img):
    if img.ndim == 2:
        return cv2.equalizeHist(img)
    ycc = cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb)
    ycc[:, :, 0] = cv2.equalizeHist(ycc[:, :, 0])
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def clahe(img, clip=2.0, grid=8):
    c = cv2.createCLAHE(clipLimit=float(clip), tileGridSize=(int(grid), int(grid)))
    if img.ndim == 2:
        return c.apply(img)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = c.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# --------------------------------------------------------------------------
# 5. Thresholding & morphology
# --------------------------------------------------------------------------
def threshold(img, method="Global", value=127):
    g = to_gray(img)
    if method == "Global":
        _, out = cv2.threshold(g, int(value), 255, cv2.THRESH_BINARY)
    elif method == "Otsu":
        _, out = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:  # Adaptive
        out = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    return out


def morphology(binary, op="Erosion", k=3, iterations=1, shape="Rectangle"):
    k = odd(k)
    shapes = {"Rectangle": cv2.MORPH_RECT,
              "Ellipse": cv2.MORPH_ELLIPSE,
              "Cross": cv2.MORPH_CROSS}
    kernel = cv2.getStructuringElement(shapes[shape], (k, k))
    it = int(iterations)
    if op == "Erosion":
        return cv2.erode(binary, kernel, iterations=it)
    if op == "Dilation":
        return cv2.dilate(binary, kernel, iterations=it)
    if op == "Opening":
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=it)
    if op == "Closing":
        return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=it)
    return cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel, iterations=it)


# --------------------------------------------------------------------------
# 6. Geometric transformations
# --------------------------------------------------------------------------
def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), float(angle), 1.0)
    return cv2.warpAffine(img, m, (w, h))


def flip(img, mode="None"):
    if mode == "Horizontal":
        return cv2.flip(img, 1)
    if mode == "Vertical":
        return cv2.flip(img, 0)
    if mode == "Both":
        return cv2.flip(img, -1)
    return img


def scale(img, factor):
    h, w = img.shape[:2]
    nw, nh = max(1, int(w * factor)), max(1, int(h * factor))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)


# --------------------------------------------------------------------------
# 7. Noise & restoration
# --------------------------------------------------------------------------
def add_gaussian_noise(img, sigma=25):
    noise = np.random.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount=0.05):
    out = img.copy()
    mask = np.random.rand(*img.shape[:2])
    out[mask < amount / 2] = 0
    out[mask > 1 - amount / 2] = 255
    return out


def psnr(a, b):
    return float(cv2.PSNR(a, b))


# --------------------------------------------------------------------------
# 8. Frequency domain
# --------------------------------------------------------------------------
def fft_spectrum(img):
    g = to_gray(img).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(g))
    mag = np.log1p(np.abs(f))
    return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def fft_filter(img, kind="Low-pass", radius=40):
    g = to_gray(img).astype(np.float32)
    h, w = g.shape
    f = np.fft.fftshift(np.fft.fft2(g))
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - h / 2) ** 2 + (xx - w / 2) ** 2)
    mask = (dist <= radius).astype(np.float32)
    if kind == "High-pass":
        mask = 1.0 - mask
    filtered = f * mask
    back = np.abs(np.fft.ifft2(np.fft.ifftshift(filtered)))
    out = cv2.normalize(back, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    mask_img = (mask * 255).astype(np.uint8)
    return out, mask_img


# --------------------------------------------------------------------------
# 9. Segmentation
# --------------------------------------------------------------------------
def kmeans_segment(img, k=4):
    data = img.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, centers = cv2.kmeans(data, int(k), None, criteria, 3,
                                    cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    seg = centers[labels.flatten()].reshape(img.shape)
    return seg
