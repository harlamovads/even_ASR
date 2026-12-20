"""Recording index and document -> recording mapping.

rec_info(stem) parses names like eve_BML,KLE_20190701_AN,IZ,PK,TK_2 into consultants, date, interviewers, part.
"""

import json
import os
import re

ALIASES = {"INaE": "INE", "BM": "BML", "KNM": "KMN", "ChMJ": "CMJ"}
AUDIO = (".mp3", ".wav", ".m4a", ".wma", ".flac")
NAME_RE = re.compile(
    r"^(?:eve|evn)_(?P<cons>[^_]+)_(?P<date>\d{6,8})(?:_(?P<rest>.*))?$", re.I
)


def norm_date(d):
    if d is None:
        return None
    if len(d) == 8:
        return d
    if len(d) == 7 and d.startswith("202"):  # 2026428 -> 20260428
        return d[:4] + "0" + d[4:]
    if len(d) == 6:  # 260502 -> 20260502
        return "20" + d
    return d


def codes(s):
    out = set()
    for c in re.split(r"[,\s]+", s or ""):
        c = re.sub(r"[^A-Za-z]", "", c)
        if c:
            out.add(ALIASES.get(c, c).upper())
    return out


def rec_info(stem):
    m = NAME_RE.match(stem)
    if not m:
        return None
    rest = m.group("rest") or ""
    parts = [p for p in rest.split("_") if p]
    intv, part, extra = set(), None, []
    for p in parts:
        if re.fullmatch(r"\d", p):
            part = int(p)
        elif re.fullmatch(r"[A-Za-z]{2,3}(,[A-Za-z]{2,3})*", p) and not intv:
            intv = codes(p)
        else:
            extra.append(p)
    return dict(
        cons=codes(m.group("cons")),
        date=norm_date(m.group("date")),
        intv=intv,
        part=part,
        extra="_".join(extra),
    )


def recordings(listing_json):
    rows = json.load(open(listing_json, encoding="utf-8"))
    items = []
    for r in rows:
        n = r["name"]
        if os.path.splitext(n)[1].lower() in AUDIO:
            items.append(n)
    # same order as v2_transcode.py (nested archive member names have no year folder)
    names = sorted(items)
    return names


def doc_key(path):
    """Session doc file name -> rec_info-like dict (transcriber suffix ignored)."""
    stem = os.path.splitext(os.path.basename(path))[0]
    stem = stem.replace("_dialogs", "")
    return rec_info(stem)


def match(doc, recs, used_years=None):
    """Candidate recordings for a session document: same date, overlapping consultants.
    recs: list of (rid, info). Returns list of rids, best first."""
    if doc is None:
        return []
    cands = [
        (rid, r)
        for rid, r in recs
        if r and r["date"] == doc["date"] and r["cons"] & doc["cons"]
    ]
    if not cands:
        return []

    def score(r):
        j = len(r["intv"] & doc["intv"]) / max(1, len(r["intv"] | doc["intv"]))
        c = len(r["cons"] & doc["cons"]) / max(1, len(r["cons"] | doc["cons"]))
        p = 1.0 if (doc["part"] is not None and r["part"] == doc["part"]) else 0.0
        return (c, j, p)

    cands.sort(key=lambda x: score(x[1]), reverse=True)
    best = score(cands[0][1])[:2]
    # keep every part of the best-matching session (multi-part recordings)
    return [rid for rid, r in cands if score(r)[:2] == best]
