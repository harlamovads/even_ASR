"""Parse every transcription source into one table of examples (one row per occurrence).

Sources: session Word files (data/unzipped/<year>/...), the three "корпус пар" files (data/), EAF files.
Output columns: src_type, src_file, order, ex_id, transcription, gloss, translation, comment, speaker_hint,
t0, t1 (interval, s), tp (point time, s), media (EAF media file), session fields.

Usage: python v2_parse.py <data_dir> <out_csv>
"""

import glob
import hashlib
import os
import re
import sys
import xml.etree.ElementTree as ET

import docx
import pandas as pd
from docx.table import Table
from docx.text.paragraph import Paragraph

ID_RE = re.compile(r"^\s*(?:\d+\s*[.)]\s*)?(?P<id>[^\s@]*@[^\s@]+?_\d+[a-zа-я]?)\s*$")
TS = r"\d{1,2}:\d{2}:\d{2}(?:[.,]\d{1,3})?"
INTERVAL_RE = re.compile(rf"({TS})\s*[—–-]+\s*({TS})")
POINT_RE = re.compile(
    r"^\s*\(?(\d{1,2}):(\d{2})(?::(\d{2}))?(?:[.,](\d{1,3}))?\)?(?=\s|$|[.,;)])"
)
QUOTE_RE = re.compile(r"^(?P<pre>[^‘“«\"']{0,12}?)\s*[‘“«\"']")
CYR_RE = re.compile(r"[А-Яа-яЁё]")


def ts2s(t):
    h, m, s = t.replace(",", ".").split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def point2s(m):
    a, b, c, frac = m.groups()
    if c is None:  # m:ss
        sec = int(a) * 60 + int(b)
    else:
        sec = int(a) * 3600 + int(b) * 60 + int(c)
    return sec + (float("0." + frac) if frac else 0.0)


def body_items(d):
    """Paragraph texts and tables in document order."""
    for el in d.element.body.iterchildren():
        tag = el.tag.split("}")[-1]
        if tag == "p":
            yield "p", Paragraph(el, d).text
        elif tag == "tbl":
            t = Table(el, d)
            rows = {}
            for r in t.rows:
                cells = [c.text.strip() for c in r.cells]
                if len(cells) >= 2 and cells[0]:
                    rows[cells[0].lower()] = cells[-1]
            yield "t", rows


def parse_docx(path, src_type):
    d = docx.Document(path)
    items = list(body_items(d))
    # does this file put point times BEFORE the example id?
    first_id = next(
        (i for i, (k, v) in enumerate(items) if k == "p" and ID_RE.match(v)), None
    )
    time_before = first_id is not None and any(
        k == "p" and POINT_RE.match(v) for k, v in items[:first_id]
    )
    header, blocks, cur = {}, [], None
    pending_tp = None
    for k, v in items:
        if k == "t":
            header = v
            continue
        if ID_RE.match(v):
            if cur:
                blocks.append(cur)
            cur = dict(
                ex_id=ID_RE.match(v).group("id"),
                lines=[],
                header=header,
                tp_pre=pending_tp,
            )
            pending_tp = None
            continue
        if not v.strip():
            continue
        if cur is None:
            m = POINT_RE.match(v)
            if m:
                pending_tp = point2s(m)
            continue
        cur["lines"].append(v)
    if cur:
        blocks.append(cur)
    rows = []
    for order, b in enumerate(blocks):
        lines = b["lines"]
        if (
            time_before and lines
        ):  # a trailing bare time line belongs to the next example
            m = POINT_RE.match(lines[-1])
            if m and not INTERVAL_RE.search(lines[-1]) and len(lines[-1].strip()) <= 12:
                if order + 1 < len(blocks):
                    blocks[order + 1]["tp_pre"] = point2s(m)
                lines = lines[:-1]
        tr = lines[0] if lines else ""
        rest = lines[1:]
        ti = next(
            (
                i
                for i, l in enumerate(rest)
                if QUOTE_RE.match(l) or l.startswith("Ожидаемое")
            ),
            None,
        )
        gloss = translation = ""
        speaker = ""
        after = rest
        if ti is not None:
            gloss = "\n".join(rest[:ti])
            translation = rest[ti]
            pre = (
                QUOTE_RE.match(translation).group("pre").strip()
                if QUOTE_RE.match(translation)
                else ""
            )
            if pre and not pre.startswith("Ожид"):
                speaker = pre
            after = rest[ti + 1 :]
        elif rest:
            gloss, after = rest[0], rest[1:]
        t0 = t1 = tp = None
        comment = []
        for l in after:
            m = INTERVAL_RE.search(l)
            if m and t0 is None:
                t0, t1 = ts2s(m.group(1)), ts2s(m.group(2))
                l = INTERVAL_RE.sub("", l).strip()
            else:
                mp = POINT_RE.match(l)
                if mp and tp is None and t0 is None:
                    tp = point2s(mp)
                    l = l[mp.end() :].strip()
            if l:
                comment.append(l)
        if tp is None and t0 is None and b["tp_pre"] is not None:
            tp = b["tp_pre"]
        h = b["header"]
        rows.append(
            dict(
                src_type=src_type,
                src_file=path,
                order=order,
                ex_id=b["ex_id"],
                transcription=tr,
                gloss=gloss,
                translation=translation,
                comment="\n".join(comment),
                speaker_hint=speaker,
                t0=t0,
                t1=t1,
                tp=tp,
                hdr_informant=h.get("информант") or h.get("информанты", ""),
                hdr_expeditor=h.get("экспедиционер", ""),
                hdr_date=h.get("дата", ""),
                hdr_others=h.get("кто ещё был на паре", ""),
                hdr_topic=h.get("примерная тематика", ""),
            )
        )
    return rows


def parse_eaf(path):
    root = ET.parse(path).getroot()
    slots = {
        s.get("TIME_SLOT_ID"): int(s.get("TIME_VALUE"))
        for s in root.iter("TIME_SLOT")
        if s.get("TIME_VALUE") is not None
    }
    media = [m.get("MEDIA_URL", "") for m in root.iter("MEDIA_DESCRIPTOR")]
    origin = [
        m.get("TIME_ORIGIN")
        for m in root.iter("MEDIA_DESCRIPTOR")
        if m.get("TIME_ORIGIN")
    ]
    ann = {}  # annotation id -> (tier, value, t0, t1, parent)
    tiers = {}
    for tier in root.iter("TIER"):
        tid = tier.get("TIER_ID")
        tiers[tid] = tier.get("PARENT_REF")
        for a in tier.iter("ANNOTATION"):
            for x in a:
                v = (x.findtext("ANNOTATION_VALUE") or "").strip()
                if x.tag == "ALIGNABLE_ANNOTATION":
                    ann[x.get("ANNOTATION_ID")] = (
                        tid,
                        v,
                        slots.get(x.get("TIME_SLOT_REF1")),
                        slots.get(x.get("TIME_SLOT_REF2")),
                        None,
                    )
                else:
                    ann[x.get("ANNOTATION_ID")] = (
                        tid,
                        v,
                        None,
                        None,
                        x.get("ANNOTATION_REF"),
                    )

    def times(aid, depth=0):
        tid, v, a, b, par = ann[aid]
        if a is not None or par is None or depth > 5:
            return a, b
        return times(par, depth + 1)

    def top(aid, depth=0):
        tid, v, a, b, par = ann[aid]
        return aid if par is None or depth > 5 else top(par, depth + 1)

    main_tier = None
    for cand in ("transcription", "текст", "Transcription", "text"):
        if cand in tiers:
            main_tier = cand
            break
    if main_tier is None:  # first top-level tier with content
        main_tier = next((t for t, p in tiers.items() if p is None), None)
    rows = []
    kids = {}
    for aid, (tid, v, a, b, par) in ann.items():
        if tid != main_tier:
            kids.setdefault(top(aid), {}).setdefault(tid, []).append(
                (a if a is not None else 0, v)
            )
    main = [(aid, x) for aid, x in ann.items() if x[0] == main_tier]
    # time-aligned dependents of independent tiers: match by overlap
    indep = {}
    for aid, (tid, v, a, b, par) in ann.items():
        if tid != main_tier and a is not None and par is None:
            indep.setdefault(tid, []).append((a, b, v))
    main.sort(key=lambda r: times(r[0])[0] or 0)
    for order, (aid, (tid, v, a, b, par)) in enumerate(main):
        a, b = times(aid)
        k = kids.get(aid, {})

        def pick(names):
            for n in names:
                for t in list(k) + list(indep):
                    if t.lower().startswith(n):
                        if t in k:
                            return " ".join(x[1] for x in sorted(k[t]))
                        hits = [
                            x[2]
                            for x in indep[t]
                            if a is not None and x[0] < b and x[1] > a
                        ]
                        if hits:
                            return " ".join(hits)
            return ""

        rows.append(
            dict(
                src_type="eaf",
                src_file=path,
                order=order,
                ex_id=aid,
                transcription=v,
                gloss=pick(["gloss", "глосс"]),
                translation=pick(["translation", "перевод"]),
                comment=pick(["comment", "коммент"]),
                speaker_hint="",
                t0=a / 1000 if a is not None else None,
                t1=b / 1000 if b is not None else None,
                tp=None,
                media=";".join(os.path.basename(m) for m in media),
                time_origin=";".join(origin),
                eaf_tier=main_tier,
            )
        )
    return rows


def main():
    data_dir, out = sys.argv[1], sys.argv[2]
    rows = []
    for p in sorted(
        glob.glob(os.path.join(data_dir, "unzipped", "**", "*.docx"), recursive=True)
    ):
        rows += parse_docx(p, "session_docx")
    for p in sorted(glob.glob(os.path.join(data_dir, "корпус пар*.docx"))):
        rows += parse_docx(p, "corpus_docx")
    seen = set()
    eafs = sorted(
        glob.glob(os.path.join(data_dir, "unzipped", "**", "*.eaf"), recursive=True)
    ) + sorted(glob.glob(os.path.join(data_dir, "*.eaf")))
    for p in eafs:
        h = hashlib.md5(open(p, "rb").read()).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        try:
            rows += parse_eaf(p)
        except Exception as e:  # noqa: BLE001
            print("EAF failed:", p, e)
    df = pd.DataFrame(rows)
    df["src_file"] = df["src_file"].map(
        lambda p: os.path.relpath(p, data_dir).replace("\\", "/")
    )
    df.to_csv(out, index=False)
    print(
        df.groupby("src_type").agg(
            n=("ex_id", "size"),
            files=("src_file", "nunique"),
            interval=("t0", lambda x: x.notna().sum()),
            point=("tp", lambda x: x.notna().sum()),
        )
    )


if __name__ == "__main__":
    main()
