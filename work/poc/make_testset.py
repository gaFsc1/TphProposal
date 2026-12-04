"""建立 OCR 測試集（有電子原檔的頁面＋對應影像）。

子命令：
  extract     從數位 PDF 抽出 Ground Truth 文字（每頁一檔）並建立 manifest
  pair-scans  把實體列印再掃描的影像（或掃描 PDF）配對到 GT  ← 建議主要用這個
  synth       以程式產生模擬掃描影像（僅作對照，結果偏樂觀）

範例：
  python make_testset.py extract --src data/source --out data/testset
  python make_testset.py pair-scans --out data/testset --scan-pdf data/scans/300gray.pdf --dpi 300 --color gray
  python make_testset.py pair-scans --out data/testset --scan-dir data/scans/200color --dpi 200 --color color
  python make_testset.py synth --out data/testset --dpi 200 300 --color color gray --stamp
"""
from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from common import load_json, save_json

IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def _manifest_path(out: Path) -> Path:
    return out / "manifest.json"


def _load_manifest(out: Path):
    p = _manifest_path(out)
    return load_json(p) if p.exists() else {"base_pages": [], "pages": []}


def _parse_pages(spec: str | None):
    """'docA.pdf:1-3,5;docB.pdf:2' → {'docA.pdf': {0,1,2,4}, ...}；未指定＝全部。"""
    if not spec:
        return None
    sel = {}
    for part in spec.split(";"):
        name, _, ranges = part.partition(":")
        pages = set()
        for r in ranges.split(","):
            if "-" in r:
                a, b = r.split("-")
                pages.update(range(int(a) - 1, int(b)))
            elif r.strip():
                pages.add(int(r) - 1)
        sel[name.strip()] = pages
    return sel


def _safe(s: str) -> str:
    return re.sub(r"[^\w\-]+", "_", s)


def _add_page(manifest, entry):
    manifest["pages"] = [p for p in manifest["pages"] if p["id"] != entry["id"]]
    manifest["pages"].append(entry)


# ---------------------------------------------------------------- extract
def cmd_extract(a):
    out = Path(a.out)
    (out / "gt").mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(out)
    known = {b["id"] for b in manifest["base_pages"]}
    sel = _parse_pages(a.pages)
    for pdf in sorted(Path(a.src).glob("*.pdf")):
        if sel is not None and pdf.name not in sel:
            continue
        doc = fitz.open(pdf)
        for pno in range(doc.page_count):
            if sel is not None and pno not in sel[pdf.name]:
                continue
            text = doc[pno].get_text("text", sort=True)
            bid = f"{_safe(pdf.stem)}_p{pno + 1:03d}"
            if len(text.strip()) < 20:
                print(f"[略過] {bid}：無文字層或字數過少，不能當 GT（需數位 PDF）")
                continue
            (out / "gt" / f"{bid}.txt").write_text(text, encoding="utf-8")
            if bid not in known:
                manifest["base_pages"].append({
                    "id": bid, "source": str(pdf.name), "page": pno + 1,
                    "gt": f"gt/{bid}.txt",
                    "key_terms": [],
                    "notes": "填寫：字型（標楷體/新細明體）、是否含表格/紅章/罕用字/注入句",
                })
            print(f"[GT] {bid}：{len(text)} 字")
    save_json(_manifest_path(out), manifest)
    print(f"\n完成。請人工檢查 {out / 'gt'}：表格頁的讀序須改成與人閱讀一致；"
          f"並在 manifest.json 的 key_terms 填入人名、地址等關鍵詞。")
    print("列印順序（pair-scans --scan-pdf 依此順序配對）：")
    for b in manifest["base_pages"]:
        print(f"  {b['id']}  ← {b['source']} 第 {b['page']} 頁")


# ---------------------------------------------------------------- pair-scans
def cmd_pair_scans(a):
    out = Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(out)
    bases = manifest["base_pages"]
    tag = f"{a.dpi}dpi-{a.color}-scan"
    pairs = []
    if a.scan_pdf:
        doc = fitz.open(a.scan_pdf)
        if doc.page_count != len(bases):
            print(f"[警告] 掃描 PDF 有 {doc.page_count} 頁，manifest 有 {len(bases)} 頁；依序配對到較少者")
        for b, pno in zip(bases, range(doc.page_count)):
            dst = out / "pages" / f"{b['id']}__{tag}.png"
            pix = doc[pno].get_pixmap(dpi=a.dpi, colorspace=fitz.csGRAY if a.color == "gray" else fitz.csRGB)
            pix.save(dst)
            pairs.append((b, dst))
    else:
        files = [f for f in Path(a.scan_dir).iterdir() if f.suffix.lower() in IMG_EXT]
        for b in bases:
            hit = [f for f in files if f.stem.startswith(b["id"])]
            if not hit:
                print(f"[缺] {b['id']}：{a.scan_dir} 內找不到以此開頭的檔案")
                continue
            dst = out / "pages" / f"{b['id']}__{tag}{hit[0].suffix.lower()}"
            shutil.copyfile(hit[0], dst)
            pairs.append((b, dst))
    for b, dst in pairs:
        _add_page(manifest, {
            "id": f"{b['id']}__{tag}", "base": b["id"], "image": f"pages/{dst.name}",
            "gt": b["gt"], "dpi": a.dpi, "color": a.color, "kind": "scan",
        })
        print(f"[配對] {b['id']} ← {dst.name}")
    save_json(_manifest_path(out), manifest)


# ---------------------------------------------------------------- synth
def _stamp_layer(size_px: int, font_path: str | None, rng: random.Random):
    layer = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    red = (200, 30, 30, 150)
    w = max(3, size_px // 30)
    d.ellipse([w, w, size_px - w, size_px - w], outline=red, width=w)
    try:
        font = ImageFont.truetype(font_path, size_px // 5) if font_path else ImageFont.load_default()
    except OSError:
        font = ImageFont.load_default()
    text = "測試\n專用章"
    bbox = d.multiline_textbbox((0, 0), text, font=font, align="center")
    tx = (size_px - (bbox[2] - bbox[0])) / 2
    ty = (size_px - (bbox[3] - bbox[1])) / 2
    d.multiline_text((tx, ty), text, fill=red, font=font, align="center")
    return layer.rotate(rng.uniform(-20, 20), resample=Image.BICUBIC)


def _degrade(img: Image.Image, dpi: int, rng: random.Random, stamp: bool, font: str | None):
    img = img.convert("RGB")
    if stamp:  # 紅章中心落在文字區域內，確保壓字
        layer = _stamp_layer(int(dpi * 1.1), font, rng)
        ys, xs = np.nonzero(np.asarray(img.convert("L")) < 128)
        if len(xs):
            k = rng.randrange(len(xs))
            cx, cy = int(xs[k]), int(ys[k])
        else:
            cx, cy = img.width // 2, img.height // 2
        img.paste(layer, (cx - layer.width // 2, cy - layer.height // 2), layer)
    angle = rng.uniform(1.0, 2.0) * rng.choice([-1, 1])
    img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))
    arr = np.asarray(img).astype(np.float32)
    arr += np.random.default_rng(rng.randint(0, 2**31)).normal(0, 8, arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img, angle


def cmd_synth(a):
    out = Path(a.out)
    (out / "pages").mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(out)
    rng = random.Random(a.seed)
    src_dir = Path(a.src) if a.src else None
    for b in manifest["base_pages"]:
        pdf = (src_dir / b["source"]) if src_dir else Path(b["source"])
        doc = fitz.open(pdf)
        page = doc[b["page"] - 1]
        for dpi in a.dpi:
            pix = page.get_pixmap(dpi=dpi)
            base_img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            for color in a.color:
                img, angle = _degrade(base_img, dpi, rng, a.stamp, a.font)
                if color == "gray":
                    img = img.convert("L")
                tag = f"{dpi}dpi-{color}-synth"
                dst = out / "pages" / f"{b['id']}__{tag}.jpg"
                img.save(dst, quality=70)  # JPEG 壓縮亦屬掃描退化之一
                _add_page(manifest, {
                    "id": f"{b['id']}__{tag}", "base": b["id"], "image": f"pages/{dst.name}",
                    "gt": b["gt"], "dpi": dpi, "color": color, "kind": "synth",
                    "synth": {"angle": round(angle, 2), "stamp": a.stamp},
                })
                print(f"[合成] {dst.name}（旋轉 {angle:+.2f}°）")
    save_json(_manifest_path(out), manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("extract")
    e.add_argument("--src", required=True, help="數位 PDF 目錄（.docx 請先另存 PDF）")
    e.add_argument("--out", required=True)
    e.add_argument("--pages", help="例：'docA.pdf:1-3,5;docB.pdf:2'；省略＝全部頁")
    e.set_defaults(fn=cmd_extract)

    p = sub.add_parser("pair-scans")
    p.add_argument("--out", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scan-pdf", help="事務機掃描輸出之 PDF，頁序須與 extract 列出之列印順序一致")
    g.add_argument("--scan-dir", help="影像目錄，檔名以 base id 開頭")
    p.add_argument("--dpi", type=int, required=True)
    p.add_argument("--color", choices=["color", "gray"], required=True)
    p.set_defaults(fn=cmd_pair_scans)

    s = sub.add_parser("synth")
    s.add_argument("--out", required=True)
    s.add_argument("--src", help="來源 PDF 目錄（預設同 extract 時之 source 檔名，相對目前目錄）")
    s.add_argument("--dpi", type=int, nargs="+", default=[200, 300])
    s.add_argument("--color", nargs="+", choices=["color", "gray"], default=["color", "gray"])
    s.add_argument("--stamp", action="store_true", help="疊加半透明紅章")
    s.add_argument("--font", default="C:/Windows/Fonts/kaiu.ttf", help="紅章文字字型")
    s.add_argument("--seed", type=int, default=20261204)
    s.set_defaults(fn=cmd_synth)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
