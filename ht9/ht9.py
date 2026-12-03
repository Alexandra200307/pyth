import cv2
import numpy as np
from skimage import data
from skimage.color import rgb2gray
from skimage.metrics import structural_similarity as ssim
import pytest

def load_grayscale_images():
    sources = [
        ("moon",   data.moon()),
        ("coffee", data.coffee()),
    ]
    out = []
    for name, img in sources:
        gray = (rgb2gray(img) * 255).astype(np.uint8) if img.ndim == 3 else img.astype(np.uint8)
        out.append((name, gray))
    return out
 
def add_gaussian_noise(image, sigma, seed):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def denoise_mean(image, ksize=3):
    return cv2.blur(image, (ksize, ksize))
 
def denoise_median(image, ksize=3):
    return cv2.medianBlur(image, ksize)
 
def denoise_gaussian(image, ksize=3, sigma=0.8):
    return cv2.GaussianBlur(image, (ksize, ksize), sigma)
 
def denoise_nlm(image, h=6, template_window=5, search_window=15):
    return cv2.fastNlMeansDenoising(image, None, h, template_window, search_window)

def compute_ssim(original, denoised):
    score, _ = ssim(original, denoised, full=True, data_range=255)
    return float(score)

SIGMA = 2.0
 
def run_experiment(sigma=SIGMA):
    items = load_grayscale_images()
    results = {"mean": [], "median": [], "gaussian": [], "nlm": []}
    per_image = {"names": [], "noisy": [], **{m: [] for m in results}}
 
    for idx, (name, orig) in enumerate(items):
        noisy = add_gaussian_noise(orig, sigma, seed=42 + idx)
        per_image["names"].append(name)
        per_image["noisy"].append(compute_ssim(orig, noisy))
        per_image["mean"].append(compute_ssim(orig, denoise_mean(noisy)))
        per_image["median"].append(compute_ssim(orig, denoise_median(noisy)))
        per_image["gaussian"].append(compute_ssim(orig, denoise_gaussian(noisy)))
        per_image["nlm"].append(compute_ssim(orig, denoise_nlm(noisy)))
 
    avg = {m: float(np.mean(per_image[m])) for m in results}
    avg["_noisy_baseline"] = float(np.mean(per_image["noisy"]))
    avg["_per_image"] = per_image
    return avg

@pytest.fixture(scope="module")
def results():
    return run_experiment(SIGMA)
 
def test_images_loaded():
    assert len(load_grayscale_images()) >= 2
 
@pytest.mark.parametrize("method", ["mean", "median", "gaussian", "nlm"])
def test_ssim_above_threshold(results, method):
    score = results[method]
    print(
        f"\n[{method}] SSIM = {score:.4f}  "
        f"(σ={SIGMA:.0f}, шум без фильтра: {results['_noisy_baseline']:.4f})"
    )
    assert score > 0.9, f"Метод {method}: SSIM = {score:.4f} ≤ 0.9"
 
if __name__ == "__main__":
    r = run_experiment()
    p = r["_per_image"]
    print(f"baseline (noisy): {r['_noisy_baseline']:.4f}\n")
    print(f"{'image':<12}{'noisy':>8}{'mean':>8}{'median':>8}{'gauss':>8}{'nlm':>8}")
    for i, name in enumerate(p["names"]):
        print(
            f"{name:<12}"
            f"{p['noisy'][i]:>8.4f}"
            f"{p['mean'][i]:>8.4f}"
            f"{p['median'][i]:>8.4f}"
            f"{p['gaussian'][i]:>8.4f}"
            f"{p['nlm'][i]:>8.4f}"
        )
    print("\nСредние:")
    for m in ("mean", "median", "gaussian", "nlm"):
        print(f"  {m:<9} {r[m]:.4f}")
