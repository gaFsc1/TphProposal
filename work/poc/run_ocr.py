"""Path A：前處理（去紅章、糾偏）→ Tesseract chi_tra，輸出行級文字、bbox、信心分數。

  python run_ocr.py --testset data/testset --run data/runs/r1
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from common import group_key, load_config, load_json, save_json


def remove_red(bgr, delta: int):
    b, g, r = (bgr[:, :, k].astype(np.int16) for k in range(3))
    mask = ((r - np.maximum(g, b)) > delta) & (r > 90)
    out = bgr.copy()
    out[mask] = 255
    return out, float(mask.mean())


def _projection_score(bw, angle):
    h, w = bw.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    r = cv2.warpAffine(bw, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    return float(np.var(r.sum(axis=1)))


def estimate_skew(gray, max_angle: float):
    """投影輪廓法：找出讓水平投影變異最大的角度（粗掃 0.5°，細掃 0.1°）。"""
    scale = 1000 / max(gray.shape[1], 1)
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    coarse = max(np.arange(-max_angle, max_angle + 1e-9, 0.5), key=lambda a: _projection_score(bw, a))
    fine = np.arange(coarse - 0.5, coarse + 0.5 + 1e-9, 0.1)
    return float(max(fine, key=lambda a: _projection_score(bw, a)))


def rotate(img, angle):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderValue=border)


def preprocess(bgr, is_color: bool, cfg):
    info = {}
    method = cfg.get("red_method", "red_channel") if (is_color and cfg["remove_red"]) else "none"
    info["red_method"] = method
    if method == "red_channel":
        # 紅章在 R 通道接近白色，黑字仍為黑色；與紅章重疊的黑字可保留
        gray = bgr[:, :, 2].copy()
    elif method == "mask":
        # 把紅色像素改白：會連帶抹掉與紅章重疊的黑字，僅供對照
        work, info["red_ratio"] = remove_red(bgr, cfg["red_delta"])
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    else:
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    angle = estimate_skew(gray, cfg["deskew_max_angle"])
    info["deskew_angle"] = round(angle, 2)
    gray = rotate(gray, angle)
    deskew_color = rotate(bgr, angle)  # 與 OCR 影像同幾何，供 VLM 裁切
    if cfg.get("median_blur"):
        gray = cv2.medianBlur(gray, cfg["median_blur"])
    if cfg.get("binarize"):
        _, gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray, deskew_color, info


def tesseract_lines(img, tcfg):
    import pytesseract

    if tcfg.get("cmd") and Path(tcfg["cmd"]).exists():
        pytesseract.pytesseract.tesseract_cmd = tcfg["cmd"]
    d = pytesseract.image_to_data(
        img, lang=tcfg["lang"], config=f"--oem {tcfg['oem']} --psm {tcfg['psm']}",
        output_type=pytesseract.Output.DICT,
    )
    groups: dict[tuple, dict] = {}
    for k in range(len(d["text"])):
        text = (d["text"][k] or "").strip()
        conf = float(d["conf"][k])
        if not text or conf < 0:
            continue
        key = (d["block_num"][k], d["par_num"][k], d["line_num"][k])
        x, y, w, h = d["left"][k], d["top"][k], d["width"][k], d["height"][k]
        g = groups.setdefault(key, {"words": [], "confs": [], "box": [x, y, x + w, y + h]})
        g["words"].append(text)
        g["confs"].append(conf)
        b = g["box"]
        g["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
    lines = []
    for idx, (_, g) in enumerate(groups.items()):  # dict 保留 Tesseract 讀序
        lines.append({
            "idx": idx,
            "text": " ".join(g["words"]),
            "bbox": g["box"],  # x1,y1,x2,y2（糾偏後座標）
            "conf_mean": round(sum(g["confs"]) / len(g["confs"]), 1),
            "conf_min": round(min(g["confs"]), 1),
        })
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config")
    ap.add_argument("--only", help="只跑 id 含此字串之頁")
    a = ap.parse_args()

    cfg = load_config(a.config)
    ts, run = Path(a.testset), Path(a.run)
    manifest = load_json(ts / "manifest.json")
    save_json(run / "run_meta.json", {"testset": str(ts.resolve()), "config": cfg})

    for page in manifest["pages"]:
        if a.only and a.only not in page["id"]:
            continue
        t0 = time.perf_counter()
        bgr = cv2.imdecode(np.fromfile(ts / page["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
        ocr_img, deskew_img, info = preprocess(bgr, page.get("color") == "color", cfg["preprocess"])
        t1 = time.perf_counter()
        lines = tesseract_lines(ocr_img, cfg["tesseract"])
        t2 = time.perf_counter()
        pre = run / "pre"
        pre.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", ocr_img)[1].tofile(pre / f"{page['id']}_ocr.png")
        cv2.imencode(".png", deskew_img)[1].tofile(pre / f"{page['id']}_deskew.png")
        save_json(run / "ocr" / f"{page['id']}.json", {
            "page_id": page["id"], "group": group_key(page), **info,
            "pre_sec": round(t1 - t0, 3), "ocr_sec": round(t2 - t1, 3), "lines": lines,
        })
        print(f"[OCR] {page['id']}：{len(lines)} 行，前處理 {t1 - t0:.1f}s，Tesseract {t2 - t1:.1f}s，"
              f"糾偏 {info['deskew_angle']:+.1f}°")


if __name__ == "__main__":
    main()
