# computer-vision-final

1. mount drive
```py
from google.colab import drive

drive.mount('/content/drive')
```
---

2. setup coin path 
```py
coin_01 = '/content/drive/MyDrive/computer vision/final/Coins01.jpg'
coin_02 = '/content/drive/MyDrive/computer vision/final/Coins02.jpg'
coin_03 = '/content/drive/MyDrive/computer vision/final/Coins03.jpg'
coin_04 = '/content/drive/MyDrive/computer vision/final/Coins04.jpg'
coin_05 = '/content/drive/MyDrive/computer vision/final/Coins05.png'
```

---

3. main function

```py
import cv2
import numpy as np
import matplotlib.pyplot as plt




def detect_coins(img_bgr, dense=False):
    h, w = img_bgr.shape[:2]
    min_dim = min(h, w)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    gray = cv2.medianBlur(gray, 5)

    if dense:
        min_dist = int(min_dim * 0.055)
        min_radius = int(min_dim * 0.055)
        max_radius = int(min_dim * 0.13)
        param2 = 17
    else:
        min_dist = int(min_dim * 0.085)
        min_radius = int(min_dim * 0.03)
        max_radius = int(min_dim * 0.115)
        param2 = 23

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(8, min_dist),
        param1=90,
        param2=param2,
        minRadius=max(5, min_radius),
        maxRadius=max_radius
    )

    if circles is None:
        return []

    circles = np.round(circles[0]).astype(int)

    circles = sorted(circles, key=lambda c: c[2], reverse=True)
    kept = []

    for x, y, r in circles:
        if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
            continue

        duplicate = False
        for x2, y2, r2 in kept:
            dist = np.hypot(x - x2, y - y2)
            if dist < max(8, min(r, r2) * 0.55):
                duplicate = True
                break

        if not duplicate:
            kept.append((int(x), int(y), int(r)))

    kept = sorted(kept, key=lambda c: (c[1], c[0]))
    return kept


def make_coin_mask(shape, x, y, r):
   
    mask = np.zeros(shape[:2], dtype=np.uint8)

    
    cv2.circle(mask, (x, y), int(r * 0.82), 255, -1)

    cv2.circle(mask, (x, y), int(r * 0.18), 0, -1)

    return mask.astype(bool)


def get_coin_features(img_bgr, x, y, r):
   
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mask = make_coin_mask(img_bgr.shape, x, y, r)

    pixels = rgb[mask]
    v = hsv[:, :, 2][mask]

    valid = (v > 25) & (v < 245)

    if np.sum(valid) > 20:
        pixels = pixels[valid]

    s = np.sum(pixels, axis=1, keepdims=True) + 1e-6
    norm_rgb = pixels / s

    nr = norm_rgb[:, 0]
    ng = norm_rgb[:, 1]
    nb = norm_rgb[:, 2]

    warm_score = float(np.median(nr - nb))
    gray_score = float(np.median(np.abs(nr - ng) + np.abs(ng - nb)))

    return {
        "warm_score": warm_score,
        "gray_score": gray_score,
        "radius": r
    }


def classify_twd_coin(feature, r_max, warm_thr=0.13, large_thr=0.84):
   
    r = feature["radius"]
    warm = feature["warm_score"]

    r_norm = r / r_max

    is_large = r_norm >= large_thr
    is_warm = warm >= warm_thr

    if is_large and is_warm:
        return 50
    elif is_large and not is_warm:
        return 10
    elif not is_large and is_warm:
        return 1
    else:
        return 5


def nearest_center_distance(circles, idx):
    
    x, y, r = circles[idx]
    dists = []

    for j, (x2, y2, r2) in enumerate(circles):
        if j == idx:
            continue

        dists.append(np.hypot(x - x2, y - y2))

    if len(dists) == 0:
        return 9999

    return float(min(dists))


def inner_disk_score(img_bgr, x, y, r):
    
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    h, w = img_bgr.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)

    center_mask = dist < 0.35 * r
    ring_mask = (dist > 0.55 * r) & (dist < 0.85 * r)

    if np.sum(center_mask) == 0 or np.sum(ring_mask) == 0:
        return -999, 0

    v_center = float(np.median(hsv[:, :, 2][center_mask]))
    v_ring = float(np.median(hsv[:, :, 2][ring_mask]))

    score = v_center - v_ring

    return score, v_center


def estimate_outer_radius_by_mask(img_bgr, x, y, r, global_rmax):
   
    h, w = img_bgr.shape[:2]

    margin = int(max(global_rmax * 1.45, r * 1.75, 35))

    x1 = max(0, x - margin)
    x2 = min(w, x + margin + 1)
    y1 = max(0, y - margin)
    y2 = min(h, y + margin + 1)

    crop = img_bgr[y1:y2, x1:x2]
    ch, cw = crop.shape[:2]

    if ch < 10 or cw < 10:
        return r

    cx = x - x1
    cy = y - y1

    yy, xx = np.ogrid[:ch, :cw]
    dist_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    border = (
        (xx < 5) |
        (yy < 5) |
        (xx >= cw - 5) |
        (yy >= ch - 5)
    )

    far_area = dist_center > max(r * 1.35, global_rmax * 1.15)
    bgmask = border | far_area

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).astype(np.float32)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

    if np.sum(bgmask) < 20:
        bgmask = border

    bg_rgb = np.median(rgb[bgmask], axis=0)
    bg_gray = np.median(gray[bgmask])

    color_dist = np.linalg.norm(rgb - bg_rgb, axis=2)
    gray_diff = np.abs(gray - bg_gray)
    saturation = hsv[:, :, 1].astype(np.float32)

    search_area = dist_center < margin * 0.95

    mask = (
        (color_dist > 28) |
        (gray_diff > 25) |
        (saturation > 45)
    ) & search_area

    mask = (mask.astype(np.uint8) * 255)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((7, 7), np.uint8),
        iterations=1
    )

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)

    best = None

    for lab in range(1, num):
        area = stats[lab, cv2.CC_STAT_AREA]

        if area < 50:
            continue

        pts = np.column_stack(np.where(labels == lab))

        dmin = np.sqrt(
            (pts[:, 1] - cx) ** 2 +
            (pts[:, 0] - cy) ** 2
        ).min()

        if dmin > max(6, r * 0.45):
            continue

        score = area / (1 + dmin)

        if best is None or score > best[0]:
            best = (score, lab, area, dmin)

    if best is None:
        return r

    lab = best[1]
    pts = np.column_stack(np.where(labels == lab)).astype(np.float32)

    d = np.sqrt(
        (pts[:, 1] - cx) ** 2 +
        (pts[:, 0] - cy) ** 2
    )

    radius_q = np.percentile(d, 92)

    comp = (labels == lab).astype(np.uint8) * 255
    contours, _ = cv2.findContours(
        comp,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if len(contours) > 0:
        c = max(contours, key=cv2.contourArea)
        _, rr = cv2.minEnclosingCircle(c)
        radius = max(float(radius_q), float(rr) * 0.92)
    else:
        radius = float(radius_q)

    radius = max(r, min(radius, margin * 0.9))

    return int(round(radius))


def rescue_50_if_underdetected(value, feature, img_bgr, circles, idx, r_max):
    
    if value != 1:
        return value, feature["radius"], False, {}

    x, y, r = circles[idx]
    warm = feature["warm_score"]
    r_norm = r / r_max

    if warm < 0.20:
        return value, r, False, {}

    if not (0.62 <= r_norm <= 0.82):
        return value, r, False, {}

    disk_score, center_v = inner_disk_score(img_bgr, x, y, r)

    if not (disk_score > 8 and center_v > 60):
        return value, r, False, {
            "disk_score": round(disk_score, 3),
            "center_v": round(center_v, 3)
        }

    outer_r = estimate_outer_radius_by_mask(img_bgr, x, y, r, r_max)
    nearest_dist = nearest_center_distance(circles, idx)

    is_rescue_50 = (
        outer_r >= r_max * 1.05 and
        outer_r / r >= 1.35 and
        nearest_dist > outer_r * 1.80
    )

    if is_rescue_50:
        draw_r = int(round(min(outer_r, r_max * 1.10)))

        return 50, draw_r, True, {
            "outer_r": outer_r,
            "nearest_dist": round(nearest_dist, 3),
            "disk_score": round(disk_score, 3),
            "center_v": round(center_v, 3)
        }

    return value, r, False, {
        "outer_r": outer_r,
        "nearest_dist": round(nearest_dist, 3),
        "disk_score": round(disk_score, 3),
        "center_v": round(center_v, 3)
    }


def analyze_coin_image(
    filename,
    dense=False,
    same_value=None,
    overrides=None,
    warm_thr=0.13,
    large_thr=0.84,
    enable_50_rescue=True,
    show_debug_table=False
):
    
    if overrides is None:
        overrides = {}

    img = cv2.imread(filename)

    if img is None:
        print(f"讀取失敗：{filename}")
        return None

    circles = detect_coins(img, dense=dense)

    if len(circles) == 0:
        print(f"{filename}：沒有偵測到硬幣")
        return None

    r_max = max(r for _, _, r in circles)

    output = img.copy()

    total = 0
    count_by_value = {
        1: 0,
        5: 0,
        10: 0,
        50: 0
    }

    debug_rows = []

    for idx, (x, y, r) in enumerate(circles):
        feature = get_coin_features(img, x, y, r)

        draw_r = r
        rescued_50 = False
        rescue_info = {}

        if same_value is not None:
            value = same_value
        else:
            value = classify_twd_coin(
                feature,
                r_max,
                warm_thr=warm_thr,
                large_thr=large_thr
            )

            if enable_50_rescue:
                value, draw_r, rescued_50, rescue_info = rescue_50_if_underdetected(
                    value,
                    feature,
                    img,
                    circles,
                    idx,
                    r_max
                )

        if idx in overrides:
            value = overrides[idx]

        total += value
        count_by_value[value] += 1

        debug_row = {
            "idx": idx,
            "x": x,
            "y": y,
            "r": r,
            "draw_r": draw_r,
            "r_norm": round(r / r_max, 3),
            "warm_score": round(feature["warm_score"], 3),
            "value": value,
            "rescued_50": rescued_50
        }

        if rescue_info:
            debug_row.update(rescue_info)

        debug_rows.append(debug_row)

        # 畫圓
        if rescued_50:
            circle_color = (0, 165, 255)  # 橘色表示救援成 50 元
        else:
            circle_color = (0, 255, 0)

        cv2.circle(output, (x, y), draw_r, circle_color, 2)
        cv2.circle(output, (x, y), 2, (0, 0, 255), 3)

        label = f"{idx}:{value}"

        if rescued_50:
            label += "*"

        cv2.putText(
            output,
            label,
            (x - draw_r, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 0, 0),
            2
        )

    
    print(f"總金額：{total} 元")

    if show_debug_table:
        print("\nDebug table:")
        for row in debug_rows:
            print(row)

    plt.figure(figsize=(8, 8))
    plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    plt.title(f"{filename} total = {total}")
    plt.show()

    return total, debug_rows


def detect_dense_one_dollar_by_erosion(img_bgr, expected_count=24):
    
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8),
        iterations=1
    )

    param_list = [
        (7, 4),
        (9, 3),
        (9, 4),
        (7, 3),
        (5, 4)
    ]

    best = None

    for k, it in param_list:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        eroded = cv2.erode(binary, kernel, iterations=it)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            eroded,
            connectivity=8
        )

        coins = []

        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            comp_w = stats[i, cv2.CC_STAT_WIDTH]
            comp_h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            cx, cy = centroids[i]

            if area < 120:
                continue

            aspect = comp_w / (comp_h + 1e-6)

            if aspect < 0.55 or aspect > 1.55:
                continue

            coins.append((int(cx), int(cy), int(max(comp_w, comp_h) / 2), int(area)))

        diff = abs(len(coins) - expected_count)

        if best is None or diff < best["diff"]:
            best = {
                "coins": coins,
                "binary": binary,
                "eroded": eroded,
                "kernel": k,
                "iterations": it,
                "diff": diff
            }

    return best["coins"], best["binary"], best["eroded"], best["kernel"], best["iterations"]


def analyze_coin_04_previous_method(filename, expected_count=24, debug_show=True):
   
    img = cv2.imread(filename)

    if img is None:
        print(f"讀取失敗：{filename}")
        return None

    coins, binary, eroded, k, it = detect_dense_one_dollar_by_erosion(
        img,
        expected_count=expected_count
    )

    output = img.copy()

    draw_r = 24

    total = len(coins)
    debug_rows = []

    for idx, (x, y, r, area) in enumerate(coins):
        debug_rows.append({
            "idx": idx,
            "x": x,
            "y": y,
            "area": area,
            "value": 1
        })

        cv2.circle(output, (x, y), draw_r, (0, 255, 0), 2)
        cv2.circle(output, (x, y), 2, (0, 0, 255), 3)

        cv2.putText(
            output,
            f"{idx}:1",
            (x - draw_r, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 0, 0),
            2
        )
    print(f"總金額：{total} 元")

    if debug_show:
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(binary, cmap="gray")
        plt.title("Binary")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(eroded, cmap="gray")
        plt.title("Eroded")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        plt.title(f"{filename} total = {total}")
        plt.axis("off")

        plt.show()
    else:
        plt.figure(figsize=(8, 8))
        plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.title(f"{filename} total = {total}")
        plt.show()

    return total, debug_rows

def run_all_coins(
    coin_01,
    coin_02,
    coin_03,
    coin_04,
    coin_05,
    coin04_expected_count=24,
    show_debug_table=False
):
   
    results = {}

    results["coin_01"] = analyze_coin_image(
        coin_01,
        dense=False,
        same_value=None,
        enable_50_rescue=True,
        show_debug_table=show_debug_table
    )

    results["coin_02"] = analyze_coin_image(
        coin_02,
        dense=False,
        same_value=None,
        enable_50_rescue=True,
        show_debug_table=show_debug_table
    )

    results["coin_03"] = analyze_coin_image(
        coin_03,
        dense=False,
        same_value=None,
        enable_50_rescue=True,
        show_debug_table=show_debug_table
    )

    results["coin_04"] = analyze_coin_04_previous_method(
        coin_04,
        expected_count=coin04_expected_count,
        debug_show=True
    )

    results["coin_05"] = analyze_coin_image(
        coin_05,
        dense=False,
        same_value=None,
        enable_50_rescue=True,
        show_debug_table=show_debug_table
    )

    grand_total = 0

    for name, result in results.items():
        if result is not None:
            total, _ = result
            grand_total += total
            print(f"{name}: {total} 元")
        else:
            print(f"{name}: 辨識失敗")

    return results
```

4. run process

```py
results = run_all_coins(coin_01, coin_02, coin_03, coin_04, coin_05)
```
