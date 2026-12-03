"""Chase-camera intrinsics at other render sizes (real-look 832x480, council/PLAN-realook-sharpness.md rank 1).

Pure numpy, so the MetaDrive env, the DrivingForward venv and the VACE venv can all import it.

The 512x288 chase camera (mrv/guide.py K_CHASE, uncropped) has a 60 deg horizontal field of view, square pixels and its
principal point at the image centre. 832x480 has a different aspect (1.733 vs 1.778), so one field of view must give.
We keep the horizontal field of view and square pixels (as the MetaDrive key renderer does: lens.setFov(60, vfov from
H / W)), so nothing is stretched and the frame grows by 6 rows top and bottom:

    s  = W / 512                        = 1.625
    fx = fy = s * 256 / tan(30 deg)     = 720.5331 (512x288: 443.4050)
    cx, cy  = W / 2, H / 2              = 416, 240
    HFOV 60.000 deg (unchanged); VFOV 2 atan(240 / fy) = 36.844 deg (512x288: 35.983 deg)

A 512x288 image maps into that 832x480 camera exactly by an isotropic x1.625 resize to 832x468 plus 6 black rows top
and bottom (``letterbox``): u' = s u, v' = s v + 6. The upscaled-control arm and the display-time 512 baseline use
this, so all three comparison arms share one pixel geometry.
"""

import math

import numpy as np

BASE_WH = (512, 288)
BASE_CROP = 32  # scorer crop rows at 512x288 (mrv/guide.py CROP)
HFOV_DEG = 60.0
CONTROL_MODES = ("native", "upscaled512")


def parse_wh(text):
    """'832x480' -> (832, 480). VACE needs both sides divisible by 16 (VAE x8, then 2x2 patches)."""
    try:
        w, h = (int(part) for part in str(text).lower().split("x"))
    except ValueError:
        raise ValueError(f"Expected WxH, got {text!r}") from None
    if w <= 0 or h <= 0 or w % 16 or h % 16:
        raise ValueError(f"{w}x{h}: both sides must be positive multiples of 16")
    return w, h


def wh_tag(wh):
    return f"{wh[0]}x{wh[1]}"


def focal(wh):
    return wh[0] / 2 / math.tan(math.radians(HFOV_DEG / 2))


def k_full(wh):
    """Uncropped chase intrinsics at W x H (square pixels, same horizontal field of view, centred)."""
    f = focal(wh)
    return np.array([[f, 0, wh[0] / 2], [0, f, wh[1] / 2], [0, 0, 1.0]])


def fov_deg(wh):
    f = focal(wh)
    return 2 * math.degrees(math.atan(wh[0] / 2 / f)), 2 * math.degrees(math.atan(wh[1] / 2 / f))


def letterbox(src_wh, dst_wh):
    """(scale, rows of padding on top) mapping a src_wh chase image into the dst_wh chase camera exactly."""
    scale = dst_wh[0] / src_wh[0]
    height = src_wh[1] * scale
    pad = (dst_wh[1] - height) / 2
    if abs(height - round(height)) > 1e-9 or abs(pad - round(pad)) > 1e-9 or pad < 0:
        raise ValueError(f"{wh_tag(src_wh)} does not letterbox into {wh_tag(dst_wh)} on whole pixels")
    return scale, int(round(pad))


def scorer_crop(wh):
    """Rows above the 512x288 scorer crop line in the W x H camera (32 at 512x288, 58 at 832x480)."""
    scale, pad = letterbox(BASE_WH, wh)
    return int(round(BASE_CROP * scale)) + pad


def control_mode_id(mode, render_wh):
    """'native' -> 'native832' / 'native512'; 'upscaled512' stays. Legacy records without one are 'native512'."""
    if mode not in CONTROL_MODES:
        raise ValueError(f"Unknown control mode {mode!r}")
    if mode == "upscaled512" and tuple(render_wh) == BASE_WH:
        raise ValueError("upscaled512 needs a render size other than 512x288")
    return f"native{render_wh[0]}" if mode == "native" else mode


def noise_shape(render_wh, frames=17):
    """Wan latent noise for one window: (1, 16, (frames + 3) // 4, H / 8, W / 8)."""
    return 1, 16, (frames + 3) // 4, render_wh[1] // 8, render_wh[0] // 8


def self_test():
    assert parse_wh("832x480") == (832, 480) and parse_wh("512X288") == (512, 288)
    for bad in ("830x480", "832", "0x480"):
        try:
            parse_wh(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    k512, k832 = k_full(BASE_WH), k_full((832, 480))
    scale, pad = letterbox(BASE_WH, (832, 480))
    assert (scale, pad) == (1.625, 6) and letterbox(BASE_WH, BASE_WH) == (1.0, 0)
    # Any 3D point lands where the letterbox moves its 512 pixel: same camera, finer pixels.
    rng = np.random.default_rng(0)
    points = rng.uniform([-20, -6, 2], [20, 6, 80], (1000, 3))
    uv512 = (points @ k512.T)[:, :2] / points[:, 2:]
    uv832 = (points @ k832.T)[:, :2] / points[:, 2:]
    assert np.abs(uv832 - (uv512 * scale + [0, pad])).max() < 1e-9
    assert abs(k832[0, 0] - k832[1, 1]) < 1e-12  # square pixels: no stretched cars
    hfov, vfov = fov_deg((832, 480))
    assert abs(hfov - 60) < 1e-9 and abs(vfov - 36.844) < 1e-3, vfov
    assert abs(fov_deg(BASE_WH)[1] - 35.983) < 1e-3
    assert scorer_crop(BASE_WH) == 32 and scorer_crop((832, 480)) == 58
    assert control_mode_id("native", (832, 480)) == "native832" and control_mode_id("native", BASE_WH) == "native512"
    assert noise_shape((832, 480)) == (1, 16, 5, 60, 104) and noise_shape(BASE_WH) == (1, 16, 5, 36, 64)
    try:
        from mrv.guide import CROP, K_CHASE, KH, KW
    except ImportError:  # the MetaDrive env has no pyquaternion; the VACE and DrivingForward venvs run this check
        return
    assert (KW, KH, CROP) == (*BASE_WH, BASE_CROP)
    legacy = K_CHASE.copy()
    legacy[1, 2] += CROP
    assert np.abs(legacy - k512).max() < 1e-9, "512x288 intrinsics differ from mrv/guide.py K_CHASE"


if __name__ == "__main__":
    self_test()
    print("chase_wh self-test passed", {wh_tag(wh): (k_full(wh)[0, 0], fov_deg(wh)) for wh in (BASE_WH, (832, 480))})
