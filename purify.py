import os
import cv2
import numpy as np
from arpy.visual import vp

INPUT_DIR = "."
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SUPPORTED = (".jpg", ".jpeg", ".png", ".bmp")

# ========= 默认参数 =========
DEFAULTS = {
    "denoise": 0.1,
    "sharpen": 10,
    "scale": 1,
    "bias": 7,
    "area": 1,
    "open": 4,
    "close": 2,
    "gain_denoise": 1.0,
    "gain_sharp": 70,
    "gain_thresh": 1.2,
    "gain_area": 0.01,
    "gain_morph": 0.3,
}


# =========================
# PARAM MAP
# =========================
def map_params(p, H, W):

    d = p["denoise"] / 10 * p["gain_denoise"]
    s = p["sharpen"] / 10 * p["gain_sharp"]
    sc = p["scale"] / 10 * p["gain_thresh"]
    b = p["bias"] / 10 * p["gain_thresh"]
    a = p["area"] / 10 * p["gain_area"]

    sigma = 0.3 + 2.0 * d
    alpha = 1 + 1.5 * s

    blockSize = int(7 + 40 * sc)
    if blockSize % 2 == 0:
        blockSize += 1

    C = 3 + 15 * b
    MIN_AREA = int(a * 0.0001 * H * W)

    return sigma, alpha, blockSize, C, MIN_AREA


# =========================
# 单参数调节（支持 back）
# =========================
def tune_loop(name, value, apply_fn):

    while True:
        print(f"\n--- tuning {name} --- current={value}")
        v = input("Enter=keep / number=new / b=back: ").strip()

        if v == "":
            return value, "ok"

        if v.lower() == "b":
            return value, "back"

        try:
            v = float(v)
        except:
            print("Invalid")
            continue

        out = apply_fn(v)
        vp(out)

        value = v


# =========================
# MAIN
# =========================
for filename in os.listdir(INPUT_DIR):

    if not filename.lower().endswith(SUPPORTED):
        continue

    print(f"\n=== {filename} ===")

    img = cv2.imread(filename)
    if img is None:
        continue

    H, W = img.shape[:2]
    params = DEFAULTS.copy()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ===== default preview =====
    sigma, alpha, blockSize, C, MIN_AREA = map_params(params, H, W)

    denoised = cv2.GaussianBlur(gray, (5, 5), sigma)
    blur = cv2.GaussianBlur(denoised, (5, 5), sigma)
    sharp = cv2.addWeighted(denoised, 1 + alpha, blur, -alpha, 0)

    binary = cv2.adaptiveThreshold(
        sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blockSize, C
    )

    morph = binary.copy()

    if params["open"] > 0:
        k = int(1 + params["open"] * params["gain_morph"])
        morph = cv2.morphologyEx(morph, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    if params["close"] > 0:
        k = int(1 + params["close"] * params["gain_morph"])
        morph = cv2.morphologyEx(morph, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(morph)

    clean = np.zeros_like(morph)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
            clean[labels == i] = 255

    print("\n--- DEFAULT RESULT ---")
    vp(clean)

    cmd = input("[Enter=accept | s=adjust | q=quit]: ").strip().lower()

    if cmd == "":
        cv2.imwrite(os.path.join(OUTPUT_DIR, filename), clean)
        print("Saved.")
        continue

    elif cmd == "q":
        exit(0)

    elif cmd != "s":
        continue

    # =========================
    # STATE MACHINE
    # =========================
    step = 0

    while step < 5:

        # STEP 0: DENOISE
        if step == 0:

            def apply_denoise(v):
                p = params.copy()
                p["denoise"] = v
                sigma, _, _, _, _ = map_params(p, H, W)
                return cv2.GaussianBlur(gray, (5, 5), sigma)

            val, state = tune_loop("denoise", params["denoise"], apply_denoise)
            params["denoise"] = val

            if state == "back":
                step = max(0, step - 1)
            else:
                sigma, _, _, _, _ = map_params(params, H, W)
                denoised = cv2.GaussianBlur(gray, (5, 5), sigma)
                step += 1

        # STEP 1: SHARPEN
        elif step == 1:

            def apply_sharpen(v):
                p = params.copy()
                p["sharpen"] = v
                sigma, alpha, _, _, _ = map_params(p, H, W)
                blur = cv2.GaussianBlur(denoised, (5, 5), sigma)
                return cv2.addWeighted(denoised, 1 + alpha, blur, -alpha, 0)

            val, state = tune_loop("sharpen", params["sharpen"], apply_sharpen)
            params["sharpen"] = val

            if state == "back":
                step -= 1
            else:
                sigma, alpha, _, _, _ = map_params(params, H, W)
                blur = cv2.GaussianBlur(denoised, (5, 5), sigma)
                sharp = cv2.addWeighted(denoised, 1 + alpha, blur, -alpha, 0)
                step += 1

        # STEP 2: THRESHOLD
        elif step == 2:

            while True:
                print("\n--- threshold (scale bias) ---")
                v = input(f"[{params['scale']} {params['bias']}] → ").strip()

                if v == "":
                    _, _, blockSize, C, _ = map_params(params, H, W)
                    binary = cv2.adaptiveThreshold(
                        sharp,
                        255,
                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                        cv2.THRESH_BINARY_INV,
                        blockSize,
                        C,
                    )
                    step += 1
                    break

                if v.lower() == "b":
                    step -= 1
                    break

                try:
                    s, b = map(float, v.split())
                    params["scale"] = s
                    params["bias"] = b
                except:
                    print("Invalid")
                    continue

                _, _, blockSize, C, _ = map_params(params, H, W)
                preview = cv2.adaptiveThreshold(
                    sharp,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY_INV,
                    blockSize,
                    C,
                )
                vp(preview)

        # STEP 3: MORPH
        elif step == 3:

            while True:
                print("\n--- morph (open close) ---")
                v = input(f"[{params['open']} {params['close']}] → ").strip()

                if v == "":
                    morph = binary.copy()

                    if params["open"] > 0:
                        k = int(1 + params["open"] * params["gain_morph"])
                        morph = cv2.morphologyEx(
                            morph, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)
                        )

                    if params["close"] > 0:
                        k = int(1 + params["close"] * params["gain_morph"])
                        morph = cv2.morphologyEx(
                            morph, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)
                        )

                    step += 1
                    break

                if v.lower() == "b":
                    step -= 1
                    break

                try:
                    o, c = map(float, v.split())
                    params["open"] = o
                    params["close"] = c
                except:
                    print("Invalid")
                    continue

                out = binary.copy()

                if params["open"] > 0:
                    k = int(1 + params["open"] * params["gain_morph"])
                    out = cv2.morphologyEx(
                        out, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)
                    )

                if params["close"] > 0:
                    k = int(1 + params["close"] * params["gain_morph"])
                    out = cv2.morphologyEx(
                        out, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)
                    )

                vp(out)

        # STEP 4: AREA
        elif step == 4:

            def apply_area(v):
                p = params.copy()
                p["area"] = v
                _, _, _, _, MIN_AREA = map_params(p, H, W)

                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(morph)

                clean = np.zeros_like(morph)
                for i in range(1, num_labels):
                    if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
                        clean[labels == i] = 255

                return clean

            val, state = tune_loop("area", params["area"], apply_area)
            params["area"] = val

            if state == "back":
                step -= 1
            else:
                clean = apply_area(params["area"])
                step += 1

    vp(clean)
    cv2.imwrite(os.path.join(OUTPUT_DIR, filename), clean)
    print("Saved.")

print("Done.")
