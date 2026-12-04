"""OCR POC 共用函式：正規化、字元對齊、指標計算、關鍵欄位規則。

對應 work/body/技術架構建議.md 第 10 節方案 (b)。
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

try:  # Windows 主控台預設 cp950，避免中文輸出失敗
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

POC_DIR = Path(__file__).resolve().parent
UNREADABLE = "□"


# ---------------------------------------------------------------- I/O
def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_config(path=None):
    return load_json(path or POC_DIR / "poc_config.json")


# ---------------------------------------------------------------- 正規化
def normalize(s: str, strip_punct: bool = False) -> str:
    """NFKC（全形轉半形、相容字轉統一字）→ 去除所有空白 →（選擇性）去標點。

    規則須與日後交本署之測試報告一致；變更時兩邊同步修改。
    """
    s = unicodedata.normalize("NFKC", s or "")
    s = "".join(ch for ch in s if not ch.isspace())
    if strip_punct:
        s = strip_punctuation(s)
    return s


def strip_punctuation(s: str) -> str:
    return "".join(ch for ch in s if not unicodedata.category(ch).startswith("P"))


# ---------------------------------------------------------------- 對齊
# 回傳 [(tag, i1, i2, j1, j2)]，hyp=辨識結果、ref=電子原檔
#   eq  ：相同          sub：替換（等長）
#   ins ：hyp 多出的字（插入錯誤，RFP 公式不扣分）
#   del ：hyp 缺漏的字（刪除錯誤）
def align(hyp: str, ref: str):
    try:
        from rapidfuzz.distance import Levenshtein
    except ImportError:
        return _align_py(hyp, ref)
    tagmap = {"equal": "eq", "replace": "sub", "delete": "ins", "insert": "del"}
    return [
        (tagmap[o.tag], o.src_start, o.src_end, o.dest_start, o.dest_end)
        for o in Levenshtein.opcodes(hyp, ref)
    ]


def _align_py(a: str, b: str):
    """純 Python Levenshtein（含回溯）；約 2,000×2,000 字以內可接受。"""
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    back = []  # 0=對角 1=上（a 多出） 2=左（a 缺漏）
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        bt = bytearray(m + 1)
        bt[0] = 1
        ai = a[i - 1]
        for j in range(1, m + 1):
            d = prev[j - 1] + (ai != b[j - 1])
            u = prev[j] + 1
            lft = cur[j - 1] + 1
            if d <= u and d <= lft:
                cur[j] = d
            elif u <= lft:
                cur[j] = u
                bt[j] = 1
            else:
                cur[j] = lft
                bt[j] = 2
        back.append(bt)
        prev = cur
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and back[i - 1][j] == 0:
            ops.append(("eq" if a[i - 1] == b[j - 1] else "sub", i - 1, i, j - 1, j))
            i, j = i - 1, j - 1
        elif i > 0 and (j == 0 or back[i - 1][j] == 1):
            ops.append(("ins", i - 1, i, j, j))
            i -= 1
        else:
            ops.append(("del", i, i, j - 1, j))
            j -= 1
    ops.reverse()
    merged = []
    for op in ops:
        if merged and merged[-1][0] == op[0] and merged[-1][2] == op[1] and merged[-1][4] == op[3]:
            t, i1, _, j1, _ = merged[-1]
            merged[-1] = (t, i1, op[2], j1, op[4])
        else:
            merged.append(op)
    return merged


COUNT_KEYS = ("ref_chars", "hyp_chars", "correct", "sub", "dele", "ins", "unordered_hit")


def char_counts(hyp: str, ref: str, ops=None):
    """依 RFP 公式所需之計數。ops 可傳入以免重算。"""
    ops = align(hyp, ref) if ops is None else ops
    c = {k: 0 for k in COUNT_KEYS}
    c["ref_chars"], c["hyp_chars"] = len(ref), len(hyp)
    for t, i1, i2, j1, j2 in ops:
        if t == "eq":
            c["correct"] += i2 - i1
        elif t == "sub":
            c["sub"] += i2 - i1
        elif t == "ins":
            c["ins"] += i2 - i1
        else:
            c["dele"] += j2 - j1
    c["unordered_hit"] = sum((Counter(hyp) & Counter(ref)).values())
    return c, ops


def rates(c):
    n = c["ref_chars"]
    if not n:
        return {"rfp_acc": None, "one_minus_cer": None, "ins_rate": None, "del_rate": None,
                "sub_rate": None, "unordered_recall": None}
    return {
        "rfp_acc": c["correct"] / n,                                   # RFP：正確辨識字元數÷總字元數
        "one_minus_cer": 1 - (c["sub"] + c["dele"] + c["ins"]) / n,   # 可能為負
        "ins_rate": c["ins"] / n,
        "del_rate": c["dele"] / n,
        "sub_rate": c["sub"] / n,
        "unordered_recall": c["unordered_hit"] / n,                   # 不計順序；診斷表格讀序問題用
    }


def add_counts(acc, c):
    for k in COUNT_KEYS:
        acc[k] = acc.get(k, 0) + c[k]
    return acc


def line_ref_spans(ops, offsets):
    """把整頁對齊結果切回各行：回傳每行在 ref 中的 [start, end)。

    行與行之間的缺漏字（整行漏切、版面分析失敗）不歸屬任何行，
    由 evaluate 另計為「切行遺漏字」。
    """
    hyp_len = offsets[-1][1] if offsets else 0
    jmap = [None] * hyp_len
    for t, i1, i2, j1, _ in ops:
        if t in ("eq", "sub"):
            for k in range(i2 - i1):
                jmap[i1 + k] = (j1 + k, True)
        elif t == "ins":
            for k in range(i1, i2):
                jmap[k] = (j1, False)
    spans = []
    for s, e in offsets:
        if s == e:
            spans.append(None)
            continue
        start = jmap[s][0]
        last_j, consumes = jmap[e - 1]
        end = last_j + 1 if consumes else last_j
        spans.append((start, max(start, end)))
    return spans


# ---------------------------------------------------------------- 關鍵欄位
_NUM = "0-9〇零一二三四五六七八九十百千萬億壹貳參肆伍陸柒捌玖拾佰仟"
KEY_PATTERNS = {
    "date": rf"(?:民國)?[{_NUM}]{{2,4}}年[{_NUM}]{{1,2}}月[{_NUM}]{{1,3}}日",
    "time": rf"[{_NUM}]{{1,3}}時[{_NUM}]{{1,3}}分",
    "amount": rf"(?:新臺幣|新台幣)?[{_NUM},]+元",
    "id_no": r"[A-Z][12][0-9]{8}",
    "law": rf"第[{_NUM}之]+條",
    "number": r"[0-9]{3,}",
}
KEY_RES = {k: re.compile(v) for k, v in KEY_PATTERNS.items()}
# 送 VLM 的觸發條件刻意寬鬆：OCR 讀錯數字時嚴格正則會失效
TRIGGER_RE = re.compile(r"[0-9]|[年月日時分元號條]|民國|新臺幣|新台幣")


def key_items_from_text(text: str):
    items = []
    for kind, rx in KEY_RES.items():
        for m in rx.finditer(text):
            items.append((kind, m.group(0)))
    return items


def fuzzy_has_term(text: str, term: str) -> bool:
    """關鍵詞（如案件已知之當事人姓名）出現，容許錯 1 字。"""
    if not term:
        return False
    if term in text:
        return True
    if len(term) < 3:
        return False
    need = len(term) - 1
    for i in range(0, max(1, len(text) - len(term) + 1)):
        window = text[i:i + len(term)]
        if sum(a == b for a, b in zip(window, term)) >= need:
            return True
    return False


def is_key_line(texts, key_terms) -> bool:
    for t in texts:
        if not t:
            continue
        if any(rx.search(t) for rx in KEY_RES.values()) or re.search(r"[0-9]", t):
            return True
        if any(fuzzy_has_term(t, normalize(k)) for k in key_terms):
            return True
    return False


def group_key(page) -> str:
    return f"{page.get('dpi', '?')}dpi-{page.get('color', '?')}-{page.get('kind', '?')}"
