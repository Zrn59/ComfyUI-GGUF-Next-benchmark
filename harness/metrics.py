"""Image / latent comparison metrics used by the analysis scripts."""
import math, os
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file


def load_png(path):
    """uint8 HxWx3 pixels only (PNG metadata such as the embedded workflow is ignored)."""
    return np.asarray(Image.open(path).convert("RGB"))


def load_latent(path):
    d = load_file(path)
    return d["latent_tensor"].float()


def pixel_identical(a, b):
    return a.shape == b.shape and bool(np.array_equal(a, b))


def psnr(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def _gauss(ws=11, sigma=1.5):
    g = torch.arange(ws, dtype=torch.float64) - ws // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2)); g /= g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b):
    """Mean SSIM over RGB channels (Wang et al. 2004, gaussian window 11/1.5), on 0..255 values."""
    x = torch.from_numpy(a).double().permute(2, 0, 1)[:, None]
    y = torch.from_numpy(b).double().permute(2, 0, 1)[:, None]
    w = _gauss()
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_x = F.conv2d(x, w); mu_y = F.conv2d(y, w)
    sxx = F.conv2d(x * x, w) - mu_x ** 2
    syy = F.conv2d(y * y, w) - mu_y ** 2
    sxy = F.conv2d(x * y, w) - mu_x * mu_y
    m = ((2 * mu_x * mu_y + C1) * (2 * sxy + C2)) / ((mu_x ** 2 + mu_y ** 2 + C1) * (sxx + syy + C2))
    return float(m.mean())


def diff_stats(a, b):
    d = np.abs(a.astype(np.int16) - b.astype(np.int16))
    return {"max_abs": int(d.max()), "mean_abs": float(d.mean()), "pct_pixels_diff": float((d.max(axis=-1) > 0).mean() * 100)}


def latent_stats(la, lb):
    if la.shape != lb.shape:
        return {"latent_shape_mismatch": [list(la.shape), list(lb.shape)]}
    d = (la - lb).abs()
    rel = float(d.norm() / (lb.norm() + 1e-12))
    return {"latent_identical": bool(torch.equal(la, lb)), "latent_max_abs": float(d.max()), "latent_rel_l2": rel}


def compare(img_a, img_b, lat_a=None, lat_b=None):
    a, b = load_png(img_a), load_png(img_b)
    r = {"pixel_identical": pixel_identical(a, b)}
    if a.shape == b.shape:
        r.update({"psnr": psnr(a, b), "ssim": ssim(a, b), **diff_stats(a, b)})
    if lat_a and lat_b:
        r.update(latent_stats(load_latent(lat_a), load_latent(lat_b)))
    return r


_lpips = None


def lpips(img_a, img_b, device=None):
    device = device or os.environ.get("LPIPS_DEVICE", "cpu")  # cpu by default: analysis must not disturb GPU benchmarks
    """LPIPS (alex). Imported lazily: only the analysis venv has the lpips package."""
    global _lpips
    import lpips as L
    if _lpips is None:
        _lpips = L.LPIPS(net="alex", verbose=False).to(device).eval()

    def t(p):
        x = torch.from_numpy(load_png(p)).float().permute(2, 0, 1)[None] / 127.5 - 1
        return x.to(device)
    with torch.no_grad():
        return float(_lpips(t(img_a), t(img_b)))
