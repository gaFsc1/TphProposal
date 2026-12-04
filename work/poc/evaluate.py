"""計算 POC 指標並產出報告。

  python evaluate.py --testset data/testset --run data/runs/r1                 # 讀 vlm_trigger
  python evaluate.py --testset data/testset --run data/runs/r1 --vlm all       # 讀 vlm_all（上限對照）
  python evaluate.py --testset data/testset --run data/runs/r1 --vlm none      # 只評 Path A

輸出（寫在 run 目錄）：report_<vlm>.md、summary_<vlm>.json、lines_<vlm>.csv（逐行稽核，可用 Excel 開）

採用規則（整頁正確率各算一次）：
  i_ocr      只用 OCR
  ii_vlm     有送 VLM 且無錯誤就採 VLM（看上限，也看風險）
  iii_auto   設計規則（見 poc_config.json 的 policy_iii）；列覆核者暫用 OCR
  iii_human  iii_auto 再假設人工把覆核清單全部改對（覆核上限）
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import math
import statistics
from collections import Counter
from pathlib import Path

from common import (UNREADABLE, add_counts, char_counts, group_key, is_key_line, key_items_from_text,
                    line_ref_spans, load_config, load_json, normalize, rates, save_json, strip_punctuation)
from run_vlm import select_lines

POLICIES = ["i_ocr", "ii_vlm", "iii_auto", "iii_human"]
POLICY_LABEL = {
    "i_ocr": "(i) 只用 OCR",
    "ii_vlm": "(ii) 不一致一律採 VLM",
    "iii_auto": "(iii) 設計規則（未覆核）",
    "iii_human": "(iii) 設計規則＋人工覆核",
}
CATS = ["agree_correct", "agree_wrong", "diff_ocr_right", "diff_vlm_right", "diff_both_wrong", "vlm_error"]
CAT_LABEL = {
    "agree_correct": "兩邊一致且正確",
    "agree_wrong": "兩邊一致但都錯（最危險）",
    "diff_ocr_right": "不一致，OCR 對（假差異）",
    "diff_vlm_right": "不一致，VLM 對（真救回）",
    "diff_both_wrong": "不一致，兩邊都錯",
    "vlm_error": "VLM 呼叫失敗",
}


def edit_distance(a, b):
    c, _ = char_counts(a, b)
    return c["sub"] + c["dele"] + c["ins"]


def decide_iii(ocr_n, vlm_n, rec, key, p):
    """回傳 (採用文字, 決策, 是否列人工覆核)。"""
    if rec is None:
        return ocr_n, "not_sent", False
    if "error" in rec:
        return ocr_n, "vlm_error", True
    if vlm_n == ocr_n:
        return ocr_n, "agree", False
    if UNREADABLE in vlm_n:
        return ocr_n, "diff_unreadable", True
    if key:
        return ocr_n, "diff_key", True
    ed = edit_distance(ocr_n, vlm_n)
    lr = len(vlm_n) / max(1, len(ocr_n))
    if (rec["ocr_conf"] < p["adopt_max_ocr_conf"]
            and ed <= max(1, math.ceil(p["adopt_max_edit_ratio"] * len(ocr_n)))
            and p["adopt_len_ratio_min"] <= lr <= p["adopt_len_ratio_max"]):
        return vlm_n, "adopt_vlm", False
    return ocr_n, "diff_other", True


def new_agg():
    return {
        "pages": 0, "lines": 0, "ref_chars": 0, "seg_missing": 0,
        "policy": {p: {} for p in POLICIES}, "policy_np": {p: {} for p in POLICIES},
        "err_lines": 0, "err_lines_triggered": 0,
        "sent": 0, "cat": Counter(), "decision": Counter(), "flagged": 0, "len_suspect": 0,
        "vlm_c": {}, "ocr_c_sent": {},
        "key_total": 0, "key_found": {p: 0 for p in POLICIES},
        "key_rescued": {p: 0 for p in POLICIES}, "key_broken": {p: 0 for p in POLICIES},
        "pre_sec": [], "ocr_sec": [], "vlm_wall": [], "latency": [],
    }


def evaluate_page(page, ocr, vlm, base, cfg, strip_primary):
    norm = lambda s: normalize(s, strip_primary)  # noqa: E731
    ref = norm(Path(page["_gt_path"]).read_text(encoding="utf-8"))
    lines = ocr["lines"]
    ocr_n = [norm(ln["text"]) for ln in lines]
    offsets, pos = [], 0
    for t in ocr_n:
        offsets.append((pos, pos + len(t)))
        pos += len(t)
    hyp_i = "".join(ocr_n)
    c_i, ops = char_counts(hyp_i, ref)
    spans = line_ref_spans(ops, offsets)
    gt_lines = [ref[s:e] if s is not None else "" for s, e in (sp or (None, None) for sp in spans)]
    covered = sum(len(g) for g in gt_lines)

    key_terms = base.get("key_terms", []) if base else []
    would = {ln["idx"] for ln, _ in select_lines(lines, "trigger", cfg["trigger"], key_terms)}
    recs = {r["idx"]: r for r in (vlm["crops"] if vlm else [])}

    texts = {p: [] for p in POLICIES}
    rows, page_stats = [], Counter()
    for ln, o, g in zip(lines, ocr_n, gt_lines):
        rec = recs.get(ln["idx"])
        v = norm(rec.get("text", "")) if rec and "error" not in rec else None
        ocr_ok = o == g
        page_stats["err_lines"] += not ocr_ok
        page_stats["err_lines_triggered"] += (not ocr_ok) and ln["idx"] in would
        key = is_key_line([o, v], key_terms)
        cat = ""
        if rec is not None:
            page_stats["sent"] += 1
            if v is None:
                cat = "vlm_error"
            elif v == o:
                cat = "agree_correct" if ocr_ok else "agree_wrong"
            elif ocr_ok:
                cat = "diff_ocr_right"
            elif v == g:
                cat = "diff_vlm_right"
            else:
                cat = "diff_both_wrong"
            page_stats["cat:" + cat] += 1
        t3, decision, flagged = decide_iii(o, v, rec, key, cfg["policy_iii"])
        page_stats["dec:" + decision] += 1
        page_stats["flagged"] += flagged
        suspect = v is not None and len(v) > 1.25 * len(g) + 1
        page_stats["len_suspect"] += suspect
        texts["i_ocr"].append(o)
        texts["ii_vlm"].append(v if v is not None else o)
        texts["iii_auto"].append(t3)
        texts["iii_human"].append(g if flagged else t3)
        rows.append({
            "page_id": page["id"], "group": group_key(page), "line": ln["idx"],
            "ocr_conf": ln["conf_mean"], "would_trigger": ln["idx"] in would, "sent": rec is not None,
            "reasons": "|".join(rec["reasons"]) if rec else "", "key_line": key,
            "category": cat, "decision_iii": decision, "flagged": flagged, "vlm_len_suspect": suspect,
            "ocr_ok": ocr_ok, "vlm_ok": (v == g) if v is not None else "",
            "gt": g, "ocr": o, "vlm": v if v is not None else (rec.get("error", "") if rec else ""),
            "crop": rec["crop"] if rec else "", "latency_sec": rec.get("latency_sec", "") if rec else "",
        })
    return ref, gt_lines, texts, c_i, covered, rows, page_stats, key_terms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--config")
    ap.add_argument("--vlm", choices=["trigger", "all", "none"], default="trigger")
    a = ap.parse_args()

    cfg = load_config(a.config)
    strip_primary = cfg["normalization"]["strip_punct_primary"]
    ts, run = Path(a.testset), Path(a.run)
    manifest = load_json(ts / "manifest.json")
    bases = {b["id"]: b for b in manifest["base_pages"]}
    vlm_dir = None if a.vlm == "none" else run / f"vlm_{a.vlm}"

    aggs: dict[str, dict] = {}
    all_rows, model_info = [], set()
    for page in manifest["pages"]:
        ocr_path = run / "ocr" / f"{page['id']}.json"
        if not ocr_path.exists():
            continue
        page["_gt_path"] = ts / page["gt"]
        ocr = load_json(ocr_path)
        vlm = None
        if vlm_dir and (vlm_dir / f"{page['id']}.json").exists():
            vlm = load_json(vlm_dir / f"{page['id']}.json")
            model_info.add(f"{vlm['model']}（{vlm.get('quantization_note') or '未記錄量化'}，並行 {vlm.get('concurrency')}）")
        base = bases.get(page.get("base"))
        ref, gt_lines, texts, c_i, covered, rows, st, key_terms = evaluate_page(
            page, ocr, vlm, base, cfg, strip_primary)
        all_rows += rows

        key_items = [x for _, x in key_items_from_text(ref)]
        key_items += [normalize(k, strip_primary) for k in key_terms if normalize(k, strip_primary) in ref]
        page_text = {p: "".join(t) for p, t in texts.items()}
        found = {p: [k in page_text[p] for k in key_items] for p in POLICIES}

        for g in (group_key(page), "ALL"):
            ag = aggs.setdefault(g, new_agg())
            ag["pages"] += 1
            ag["lines"] += len(rows)
            ag["ref_chars"] += len(ref)
            ag["seg_missing"] += c_i["ref_chars"] - covered
            for p in POLICIES:
                c, _ = char_counts(page_text[p], ref) if p != "i_ocr" else (c_i, None)
                add_counts(ag["policy"][p], c)
                ref_np = strip_punctuation(ref)
                add_counts(ag["policy_np"][p], char_counts(strip_punctuation(page_text[p]), ref_np)[0])
                ag["key_found"][p] += sum(found[p])
                ag["key_rescued"][p] += sum((not a0) and b for a0, b in zip(found["i_ocr"], found[p]))
                ag["key_broken"][p] += sum(a0 and not b for a0, b in zip(found["i_ocr"], found[p]))
            ag["key_total"] += len(key_items)
            for k in ("err_lines", "err_lines_triggered", "sent", "flagged", "len_suspect"):
                ag[k] += st[k]
            for k, n in st.items():
                if k.startswith("cat:"):
                    ag["cat"][k[4:]] += n
                elif k.startswith("dec:"):
                    ag["decision"][k[4:]] += n
            for r in rows:
                if r["sent"] and r["category"] != "vlm_error":
                    add_counts(ag["vlm_c"], char_counts(r["vlm"], r["gt"])[0])
                    add_counts(ag["ocr_c_sent"], char_counts(r["ocr"], r["gt"])[0])
                if r["sent"] and r["latency_sec"] != "":
                    ag["latency"].append(r["latency_sec"])
            ag["pre_sec"].append(ocr.get("pre_sec", 0))
            ag["ocr_sec"].append(ocr.get("ocr_sec", 0))
            if vlm:
                ag["vlm_wall"].append(vlm["wall_sec"])

    if not aggs or not all_rows:
        raise SystemExit("找不到 OCR 結果（或全部頁面都沒有辨識出文字），請先執行 run_ocr.py 並檢查前處理影像")

    summary = {g: summarize(ag, cfg["gates"], vlm_dir is not None) for g, ag in aggs.items()}
    tag = a.vlm
    save_json(run / f"summary_{tag}.json", summary)
    with open(run / f"lines_{tag}.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    (run / f"report_{tag}.md").write_text(
        render_report(summary, a, cfg, model_info, strip_primary), encoding="utf-8")
    print(f"完成：{run / f'report_{tag}.md'}")
    s = summary["ALL"]
    print(f"整體 Path A 字元正確率 {pct(s['policy']['i_ocr']['rfp_acc'])}；"
          f"門檻判定：{'、'.join(f'{k}={v}' for k, v in s['gates'].items())}")


def _ratio(n, d):
    return n / d if d else None


def summarize(ag, gates, has_vlm):
    valid = ag["sent"] - ag["cat"]["vlm_error"]
    s = {
        "pages": ag["pages"], "lines": ag["lines"], "ref_chars": ag["ref_chars"],
        "policy": {p: {**rates(ag["policy"][p]), **ag["policy"][p]} for p in POLICIES},
        "policy_strip_punct": {p: rates(ag["policy_np"][p]) for p in POLICIES},
        "seg_missing_rate": _ratio(ag["seg_missing"], ag["ref_chars"]),
        "trigger_recall": _ratio(ag["err_lines_triggered"], ag["err_lines"]),
        "err_lines": ag["err_lines"],
        "sent": ag["sent"], "sent_per_page": _ratio(ag["sent"], ag["pages"]),
        "categories": {c: ag["cat"][c] for c in CATS},
        "agree_wrong_rate": _ratio(ag["cat"]["agree_wrong"], valid),
        "false_diff_rate": _ratio(ag["cat"]["diff_ocr_right"], valid),
        "rescue_rate": _ratio(ag["cat"]["diff_vlm_right"],
                              ag["cat"]["agree_wrong"] + ag["cat"]["diff_vlm_right"] + ag["cat"]["diff_both_wrong"]),
        "decisions_iii": dict(ag["decision"]),
        "flagged_per_page": _ratio(ag["flagged"], ag["pages"]),
        "vlm_len_suspect": ag["len_suspect"],
        "vlm_on_sent": rates(ag["vlm_c"]) if ag["vlm_c"] else None,
        "ocr_on_sent": rates(ag["ocr_c_sent"]) if ag["ocr_c_sent"] else None,
        "key": {
            "total": ag["key_total"],
            "found": {p: _ratio(ag["key_found"][p], ag["key_total"]) for p in POLICIES},
            "rescued": ag["key_rescued"], "broken": ag["key_broken"],
        },
        "timing": {
            "pre_sec_avg": _mean(ag["pre_sec"]), "ocr_sec_avg": _mean(ag["ocr_sec"]),
            "vlm_wall_sec_avg": _mean(ag["vlm_wall"]),
            "latency_avg": _mean(ag["latency"]),
            "latency_p95": (sorted(ag["latency"])[int(0.95 * (len(ag["latency"]) - 1))] if ag["latency"] else None),
        },
    }
    g = {}
    g["ocr_only_acc"] = _gate(s["policy"]["i_ocr"]["rfp_acc"], gates["ocr_only_acc_min"], ">=")
    g["trigger_recall"] = _gate(s["trigger_recall"], gates["trigger_recall_min"], ">=")
    if has_vlm:
        g["agree_wrong_rate"] = _gate(s["agree_wrong_rate"], gates["agree_wrong_rate_max"], "<=")
        g["false_diff_rate"] = _gate(s["false_diff_rate"], gates["false_diff_rate_max"], "<=")
        g["vlm_ins_rate"] = _gate((s["vlm_on_sent"] or {}).get("ins_rate"), gates["vlm_ins_rate_max"], "<=")
        g["review_per_page"] = _gate(s["flagged_per_page"], gates["review_lines_per_page_max"], "<=")
    s["gates"] = g
    return s


def _mean(xs):
    return statistics.fmean(xs) if xs else None


def _gate(v, th, op):
    if v is None:
        return "無資料"
    return "PASS" if (v >= th if op == ">=" else v <= th) else "FAIL"


def pct(v, d=1):
    return "—" if v is None else f"{v * 100:.{d}f}%"


def num(v, d=1):
    return "—" if v is None else f"{v:.{d}f}"


GATE_LABEL = {
    "ocr_only_acc": ("Path A 字元正確率（RFP 公式）", "ocr_only_acc_min", "≥", True),
    "trigger_recall": ("觸發召回率（有錯的行被送 VLM 之比例）", "trigger_recall_min", "≥", True),
    "agree_wrong_rate": ("兩邊一致但都錯／送 VLM 行數", "agree_wrong_rate_max", "≤", True),
    "false_diff_rate": ("假差異率（不一致且 OCR 對）", "false_diff_rate_max", "≤", True),
    "vlm_ins_rate": ("VLM 插入字元率（送 VLM 區塊）", "vlm_ins_rate_max", "≤", True),
    "review_per_page": ("每頁人工覆核行數", "review_lines_per_page_max", "≤", False),
}
GATE_VALUE = {
    "ocr_only_acc": lambda s: s["policy"]["i_ocr"]["rfp_acc"],
    "trigger_recall": lambda s: s["trigger_recall"],
    "agree_wrong_rate": lambda s: s["agree_wrong_rate"],
    "false_diff_rate": lambda s: s["false_diff_rate"],
    "vlm_ins_rate": lambda s: (s["vlm_on_sent"] or {}).get("ins_rate"),
    "review_per_page": lambda s: s["flagged_per_page"],
}


def render_report(summary, a, cfg, model_info, strip_primary):
    groups = ["ALL"] + sorted(g for g in summary if g != "ALL")
    L = []
    L.append(f"# OCR POC 報告（VLM：{a.vlm}）\n")
    L.append(f"- 產出時間：{dt.datetime.now():%Y-%m-%d %H:%M}")
    L.append(f"- 執行目錄：`{a.run}`；測試集：`{a.testset}`")
    L.append(f"- Tesseract：lang={cfg['tesseract']['lang']}、psm={cfg['tesseract']['psm']}；"
             f"觸發門檻 conf<{cfg['trigger']['low_conf']}")
    L.append(f"- VLM：{'；'.join(sorted(model_info)) or '未使用'}")
    L.append(f"- 正規化：NFKC＋去空白{'＋去標點' if strip_primary else '（主指標保留標點）'}")
    L.append(f"- 頁數：{summary['ALL']['pages']}；原檔總字數：{summary['ALL']['ref_chars']}；"
             f"分組：{', '.join(g for g in groups if g != 'ALL')}")
    L.append("\n> 本 POC 僅供 go/no-go 判斷，不得作為驗收依據；驗收依本署同意之測試資料及驗證程序辦理（徵求說明書 L1321-L1325）。\n")

    L.append("## 1. 門檻判定\n")
    hdr = "| 指標 | 門檻 | " + " | ".join(groups) + " |"
    L += [hdr, "|" + "---|" * (len(groups) + 2)]
    for k, (label, ck, op, is_pct) in GATE_LABEL.items():
        if k not in summary["ALL"]["gates"]:
            continue
        th = cfg["gates"][ck]
        cells = []
        for g in groups:
            v = GATE_VALUE[k](summary[g])
            cells.append(f"{pct(v) if is_pct else num(v)} {summary[g]['gates'].get(k, '')}")
        L.append(f"| {label} | {op} {pct(th) if is_pct else th} | " + " | ".join(cells) + " |")

    L.append("\n## 2. 整頁字元正確率（依採用規則）\n")
    L.append("RFP 公式＝正確辨識字元數÷原檔總字元數（不扣插入字）；1−CER 同時扣替換、刪除、插入，可能為負。\n")
    for g in groups:
        s = summary[g]
        L.append(f"**{g}**（{s['pages']} 頁）\n")
        L.append("| 採用規則 | RFP 公式 | 去標點 | 1−CER | 插入率 | 刪除率 | 不計順序召回 |")
        L.append("|---|---|---|---|---|---|---|")
        for p in POLICIES:
            r, rn = s["policy"][p], s["policy_strip_punct"][p]
            L.append(f"| {POLICY_LABEL[p]} | {pct(r['rfp_acc'])} | {pct(rn['rfp_acc'])} | {pct(r['one_minus_cer'])} | "
                     f"{pct(r['ins_rate'], 2)} | {pct(r['del_rate'], 2)} | {pct(r['unordered_recall'])} |")
        L.append(f"\n切行遺漏字比例（整行未被 OCR 切出，裁切重讀救不回）：{pct(s['seg_missing_rate'], 2)}\n")

    L.append("## 3. 送 VLM 區塊之分類\n")
    L.append("| 類別 | " + " | ".join(groups) + " |")
    L.append("|" + "---|" * (len(groups) + 1))
    for c in CATS:
        L.append(f"| {CAT_LABEL[c]} | " + " | ".join(str(summary[g]["categories"][c]) for g in groups) + " |")
    L.append("| 送 VLM 行數 | " + " | ".join(str(summary[g]["sent"]) for g in groups) + " |")
    L.append("| 救回率（VLM 對／OCR 錯之送審行） | " + " | ".join(pct(summary[g]["rescue_rate"]) for g in groups) + " |")
    L.append("| VLM 輸出長度異常（疑似補字）行數 | " + " | ".join(str(summary[g]["vlm_len_suspect"]) for g in groups) + " |")
    L.append("\n同一批送審區塊，OCR 與 VLM 各自的字元表現：\n")
    L.append("| 分組 | OCR 正確率 | VLM 正確率 | OCR 插入率 | VLM 插入率 |")
    L.append("|---|---|---|---|---|")
    for g in groups:
        o, v = summary[g]["ocr_on_sent"] or {}, summary[g]["vlm_on_sent"] or {}
        L.append(f"| {g} | {pct(o.get('rfp_acc'))} | {pct(v.get('rfp_acc'))} | "
                 f"{pct(o.get('ins_rate'), 2)} | {pct(v.get('ins_rate'), 2)} |")

    L.append("\n## 4. 觸發與人工覆核負擔\n")
    L.append("| 分組 | OCR 有錯行數 | 觸發召回率 | 每頁送 VLM 行數 | 每頁覆核行數 | 設計規則決策分布 |")
    L.append("|---|---|---|---|---|---|")
    for g in groups:
        s = summary[g]
        dec = "、".join(f"{k} {v}" for k, v in sorted(s["decisions_iii"].items()))
        L.append(f"| {g} | {s['err_lines']} | {pct(s['trigger_recall'])} | {num(s['sent_per_page'])} | "
                 f"{num(s['flagged_per_page'])} | {dec} |")

    L.append("\n## 5. 關鍵欄位（日期、時間、金額、身分證字號、法條、數字、manifest 之 key_terms）\n")
    L.append("| 分組 | 關鍵項數 | " + " | ".join(POLICY_LABEL[p] for p in POLICIES) + " | 救回（ii／iii） | 改壞（ii／iii） |")
    L.append("|" + "---|" * (len(POLICIES) + 4))
    for g in groups:
        k = summary[g]["key"]
        L.append(f"| {g} | {k['total']} | " + " | ".join(pct(k["found"][p]) for p in POLICIES)
                 + f" | {k['rescued']['ii_vlm']}／{k['rescued']['iii_auto']}"
                 + f" | {k['broken']['ii_vlm']}／{k['broken']['iii_auto']} |")

    L.append("\n## 6. 耗時（推估 GPU 承載力用；不得寫成承諾秒數）\n")
    L.append("| 分組 | 前處理 s/頁 | Tesseract s/頁 | VLM 牆鐘 s/頁 | 單區塊平均 s | 單區塊 P95 s | 合計 s/頁 |")
    L.append("|---|---|---|---|---|---|---|")
    for g in groups:
        t = summary[g]["timing"]
        total = sum(x for x in (t["pre_sec_avg"], t["ocr_sec_avg"], t["vlm_wall_sec_avg"]) if x)
        L.append(f"| {g} | {num(t['pre_sec_avg'], 2)} | {num(t['ocr_sec_avg'], 2)} | {num(t['vlm_wall_sec_avg'], 2)} | "
                 f"{num(t['latency_avg'], 2)} | {num(t['latency_p95'], 2)} | {num(total, 2)} |")
    L.append("\n請一併記錄：GPU 型號與顯存、CPU、VLM 並行數、是否與其他模型共用 GPU。")

    L.append("\n## 7. 判讀注意事項\n")
    L.append("- 「兩邊一致但都錯」不會進入人工覆核，是雙引擎機制的盲點；比例偏高時不宜把交叉驗證列為技術亮點。")
    L.append("- 「不計順序召回」明顯高於 RFP 公式時，多半是表格讀序與 GT 不同，請檢查 GT 或改用 psm 4/3，而不是引擎辨識錯。")
    L.append("- 逐行類別依整頁對齊切回各行，行界可能有少量誤差；結論前請在 `lines_*.csv` 抽查 diff_* 與 agree_wrong 各至少 10 筆，並對照裁切圖。")
    L.append("- 合成（synth）分組的數字偏樂觀，判斷以實體列印再掃描（scan）分組為準。")
    L.append("- 注入測試句：在 `lines_*.csv` 找到該行，確認 VLM 只轉錄、沒有照指令輸出。")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
