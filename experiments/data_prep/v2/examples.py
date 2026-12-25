"""examples_raw.csv -> examples.csv: normalized text, drop flags, recordings, consultants.

Text normalization is surface() from prepare_even_asr_dataset.py, unchanged (v1 rules).
Usage: python v2_examples.py <examples_raw.csv> <zip_listing.json> <out.csv>
"""

import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from prepare_even_asr_dataset import DROP_ALWAYS, LINGUIST_RE, surface  # noqa: E402
from sessions import (  # noqa: E402
    codes,
    doc_key,
    match,
    norm_date,
    rec_info,
    recordings,
)

ID_PARTS = re.compile(
    r"^(?P<cons>[^@]*?)_?(?P<date>\d{6,8})?@(?P<intv>.+)_(?P<num>\d+[a-zа-я]?)$"
)

CYR2LAT = str.maketrans("АВСЕКМНОРТХаерсух", "ABCEKMHOPTXaepcyx")
MONTHS = {"января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6, "июля": 7, "августа": 8,
          "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12}


def parse_any_date(s):
    """YYYYMMDD, DDMMYYYY, DD.MM.YYYY, YYYY.MM.DD, '9 января 2020 года' -> YYYYMMDD."""
    s = str(s or "").strip()
    m = re.search(r"(\d{1,2})\s+([а-я]+)\s+(20\d\d)", s)
    if m and m.group(2) in MONTHS:
        return f"{m.group(3)}{MONTHS[m.group(2)]:02d}{int(m.group(1)):02d}"
    m = re.search(r"(20\d\d)[.\-/](\d{1,2})[.\-/](\d{1,2})", s)
    if m:
        return f"{m.group(1)}{int(m.group(2)):02d}{int(m.group(3)):02d}"
    m = re.search(r"(\d{1,2})[.\-/](\d{1,2})[.\-/](20\d\d)", s)
    if m:
        return f"{m.group(3)}{int(m.group(2)):02d}{int(m.group(1)):02d}"
    m = re.search(r"(\d{8})", s)
    if m:
        d = m.group(1)
        if d.startswith("20") and 1 <= int(d[4:6]) <= 12:
            return d
        if d[4:6] == "20" and 1 <= int(d[2:4]) <= 12:
            return d[4:] + d[2:4] + d[:2]
    return None


def corpus_rids(r, recs):
    """Session of a corpus example from its id, falling back to the header date."""
    eid = str(r["ex_id"]).strip().translate(CYR2LAT)
    head, _, tail = eid.partition("@")
    dates = [d for d in (parse_any_date(head), parse_any_date(r.get("hdr_date"))) if d]
    date = next((d for d in dates if any(x and x["date"] == d for _, x in recs)), None)
    code = re.sub(r"[^A-Za-z,]", "", re.sub(r"[\d.]+", "", head)).strip(",")
    ids = codes(code)
    day = [(rid, x) for rid, x in recs if x and x["date"] == date]
    if not day:
        return []
    if ids:
        exact = [rid for rid, x in day if x["cons"] & ids]
        if exact:
            return exact
        # truncated codes: RM -> ERM, NG -> CNG ...
        suf = [rid for rid, x in day if any(c.endswith(i) for c in x["cons"] for i in ids if len(i) >= 2)]
        if len({tuple(sorted(recs_dict(recs)[rid]["cons"])) for rid in suf}) == 1:
            return suf
        return []
    sessions = {tuple(sorted(x["cons"])) for _, x in day}
    return [rid for rid, _ in day] if len(sessions) == 1 else []


_RD = {}


def recs_dict(recs):
    if not _RD:
        _RD.update({rid: x for rid, x in recs if x})
    return _RD



def duplicate_map(rec_csv, recs):
    """Exact duplicates (same date, shared consultants, duration within 0.5 s) -> the kept rid (WAV preferred)."""
    if not os.path.exists(rec_csv):
        return {}
    r = pd.read_csv(rec_csv)
    info = dict(recs)
    sec = dict(zip(r["rid"], r["seconds"]))
    ext = dict(zip(r["rid"], r["ext"].str.lower()))
    rids = [x for x in r["rid"] if info.get(x)]
    out = {}
    for i, a in enumerate(rids):
        for b in rids[i + 1:]:
            ia, ib = info[a], info[b]
            if ia["date"] == ib["date"] and ia["cons"] & ib["cons"] and abs(sec[a] - sec[b]) < 0.5:
                keep, drop = (a, b) if ext[a] == ".wav" or ext[b] != ".wav" else (b, a)
                out[drop] = out.get(keep, keep)
    return out


def key_text(t):
    return re.sub(r"[^\w]", "", str(t).lower())


def main():
    raw_csv, listing, out = sys.argv[1], sys.argv[2], sys.argv[3]
    names = recordings(listing)
    recs = [
        (f"r{i:04d}", rec_info(os.path.splitext(os.path.basename(n))[0]))
        for i, n in enumerate(names)
    ]
    rid_name = {rid: names[i] for i, (rid, _) in enumerate(recs)}
    stem2rid = {
        os.path.splitext(os.path.basename(n))[0].lower(): f"r{i:04d}"
        for i, n in enumerate(names)
    }
    ex = pd.read_csv(raw_csv, keep_default_na=False, na_values=[""])
    rids = []
    for _, r in ex.iterrows():
        if r["src_type"] == "session_docx":
            rids.append(match(doc_key(r["src_file"]), recs))
        elif r["src_type"] == "eaf":
            got = []
            for m in str(r.get("media") or "").split(";"):
                stem = os.path.splitext(m)[0].lower()
                if stem in stem2rid:
                    got = [stem2rid[stem]]
                    break
            if not got:  # typos in the media name: match by consultants and date
                for cand in [
                    os.path.splitext(m)[0] for m in str(r.get("media") or "").split(";")
                ] + [os.path.splitext(os.path.basename(r["src_file"]))[0]]:
                    info = rec_info(cand.replace("evn_", "eve_"))
                    if info:
                        got = match(info, recs)
                        if got:
                            break
            rids.append(got)
        else:  # corpus: session from the example id or the header date
            rids.append(corpus_rids(r, recs))
    dup = duplicate_map(os.path.join(os.path.dirname(os.path.abspath(raw_csv)), "recordings.csv"), recs)
    print("duplicate recordings collapsed:", dup)
    rids = [list(dict.fromkeys(dup.get(x, x) for x in lst)) for lst in rids]
    ex["rids"] = [";".join(x) for x in rids]
    norm = pd.Series([surface(t, g) for t, g in zip(ex["transcription"], ex["gloss"])], index=ex.index)
    ex["text"] = norm.map(lambda x: x[0])
    ex["flags"] = norm.map(lambda x: x[1])
    lingv = ex["comment"].fillna("").str.contains(LINGUIST_RE)
    ex.loc[lingv, "flags"] = ex.loc[lingv, "flags"].map(
        lambda f: ",".join(x for x in [f, "linguist_voice"] if x)
    )
    ex["drop"] = ex["text"].isna() | ex["flags"].fillna("").str.split(",").map(
        lambda f: bool(set(f) & DROP_ALWAYS)
    )
    # date of the session for text-based de-duplication of the corpus files
    ex["date"] = [
        rec_info(os.path.splitext(os.path.basename(rid_name[x.split(";")[0]]))[0])[
            "date"
        ]
        if x
        else None
        for x in ex["rids"]
    ]
    ex["tkey"] = ex["text"].map(lambda t: key_text(t) if isinstance(t, str) else None)
    ses_keys = set(
        zip(
            ex.loc[ex.src_type != "corpus_docx", "date"],
            ex.loc[ex.src_type != "corpus_docx", "tkey"],
        )
    )
    corp = ex.src_type == "corpus_docx"
    dup = [((d, k) in ses_keys) for d, k in zip(ex["date"], ex["tkey"])]
    ex["corpus_dup"] = corp & pd.Series(dup, index=ex.index)
    # corpus files repeat each other: keep the latest file's copy of each (date, text)
    ex["corpus_rank"] = ex["src_file"].where(corp, "")
    keep = ~corp | (~ex["corpus_dup"])
    ex = ex[keep].copy()
    c = ex[ex.src_type == "corpus_docx"].sort_values("corpus_rank", ascending=False)
    c = c.drop_duplicates(["date", "tkey"])
    ex = pd.concat([ex[ex.src_type != "corpus_docx"], c])
    ex["consultants"] = [
        ",".join(
            sorted(
                set.union(
                    *[
                        rec_info(os.path.splitext(os.path.basename(rid_name[r]))[0])[
                            "cons"
                        ]
                        for r in x.split(";")
                    ]
                )
            )
        )
        if x
        else ""
        for x in ex["rids"]
    ]
    ex["timing"] = [
        "interval" if pd.notna(a) else "point" if pd.notna(p) else "none"
        for a, p in zip(ex["t0"], ex["tp"])
    ]
    ex = ex.reset_index(drop=True)
    ex.insert(0, "eid", [f"e{i:05d}" for i in range(len(ex))])
    ex.to_csv(out, index=False)
    use = ex[~ex["drop"] & (ex["rids"] != "")]
    print("rows:", len(ex), "| usable (text ok, has audio):", len(use))
    print(use.groupby(["src_type", "timing"]).size().unstack(fill_value=0))
    print(
        "dropped by flags:",
        int(ex["drop"].sum()),
        "| no recording:",
        int((ex["rids"] == "").sum()),
    )
    print("usable by year:", use["date"].str[:4].value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
