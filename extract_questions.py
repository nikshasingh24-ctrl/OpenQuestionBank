#!/usr/bin/env python3
"""
Generalised PDF question extractor.

For any PDF (problem sets, textbooks, one or two columns) it:
  1. reads every text/image block with its position and font size,
  2. auto-detects how questions are numbered ("Problem 3", "3.", "3.14", "(3)"...),
  3. validates the numbering is sequential (filters stray numbers in body text),
  4. crops each question as one PNG (stitching across columns/pages),
     optionally using LlamaParse for page layout (--llamaparse),
  5. writes questions.jsonl with text + image path + page/bbox metadata
     (text is for embedding/retrieval, image is for display).

Usage:
  python extract_questions.py book.pdf --out out/
  python extract_questions.py book.pdf --out out/ --pages 120-140
  python extract_questions.py book.pdf --out out/ --sections "Review Questions|Problems"
  python extract_questions.py book.pdf --out out/ --report --sheet
  python extract_questions.py book.pdf --out out/ --pages 20-80 --llamaparse   # needs LLAMA_CLOUD_API_KEY
  python extract_questions.py book.pdf --out out/ --pattern '^Exercise\\s+(\\d+)'
"""
import argparse
import json
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

import pymupdf as fitz  # PyMuPDF
from PIL import Image

# Candidate numbering styles. Each needs exactly one capture group = the number.
PATTERNS = {
    "word":      r"^\s*(?:Problem|Question|Exercise|Ex\.?|Q)\s*[-\u2013.:]?\s*(\d+(?:\.\d+)*)(?!\d)(?!\s*\.\s*$)(?!\x20(?-i:[a-z]))",
    "dotted":    r"^\s*(\d+)\s*[.)](?!\d)",
    "chapter":   r"^\s*(\d+\.\d+)\s*[.)]?(?!\d)\s",
    "paren":     r"^\s*\(\s*(\d+)\s*\)",
    "bracket":   r"^\s*\[\s*(\d+)\s*\]",
}


# ------------------------------------------------- LlamaParse layout (optional) ---
HEADER_TYPES = {"header", "footer", "page_header", "page_footer"}
FIGURE_TYPES = {"image", "table", "figure", "chart", "picture"}


def _to_dict(x):
    return x.model_dump() if hasattr(x, "model_dump") else x


def fetch_layout(pdf_path, pages, tier="agentic"):
    """Send ONLY the selected pages to LlamaParse and return its layout items.

    Returns {pdf_page_index: {page_width, page_height, items:[{type, bbox:[{x,y,w,h}]}]}}.
    Needs:  pip install llama-cloud   and   LLAMA_CLOUD_API_KEY in the environment.
    """
    from llama_cloud import LlamaCloud

    sub = fitz.open(pdf_path)
    sub.select(pages)                    # keep just the pages we need (saves credits)
    tmp = Path(tempfile.mkdtemp()) / "subset.pdf"
    sub.save(tmp)

    client = LlamaCloud()
    f = client.files.create(file=str(tmp), purpose="parse")
    result = client.parsing.parse(file_id=f.id, tier=tier, version="latest",
                                  expand=["items"])
    data = _to_dict(result.items)
    layout = {}
    for pg in data["pages"]:
        if not pg.get("success", True) or not pg.get("items"):
            continue
        pno = pages[pg["page_number"] - 1]   # match by page_number, not array index
        items = []
        for it in pg["items"]:
            boxes = it.get("bbox") or []
            if isinstance(boxes, dict):
                boxes = [boxes]
            items.append(dict(type=str(it.get("type", "")).lower(),
                              bbox=[dict(x=b["x"], y=b["y"], w=b["w"], h=b["h"])
                                    for b in boxes]))
        layout[pno] = dict(page_width=pg["page_width"], page_height=pg["page_height"],
                           items=items)
    return layout


def load_layout(path):
    raw = json.load(open(path, encoding="utf-8"))
    return {int(k): v for k, v in raw.items()}


def apply_layout(page_units, page, lay):
    """Tag each PyMuPDF line with the LlamaParse item it belongs to; add figures."""
    sx = page.rect.width / lay["page_width"]
    sy = page.rect.height / lay["page_height"]
    boxes = []   # (item index, type, (x0, y0, x1, y1) in PyMuPDF points)
    for idx, it in enumerate(lay["items"]):
        for b in it["bbox"]:
            boxes.append((idx, it["type"], (b["x"] * sx, b["y"] * sy,
                                            (b["x"] + b["w"]) * sx, (b["y"] + b["h"]) * sy)))
    kept = []
    for u in page_units:
        if u["kind"] != "text":
            continue                       # PyMuPDF image blocks: layout figures replace them
        x0, y0, x1, y1 = u["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        best = None
        for idx, typ, (a, b_, c, d) in boxes:
            dist = max(a - cx, 0, cx - c) ** 2 + max(b_ - cy, 0, cy - d) ** 2
            if best is None or dist < best[0]:
                best = (dist, idx, typ)
        if best is None:
            kept.append(u)
            continue
        dist, idx, typ = best
        u["item"] = idx
        u["itype"] = typ if dist <= 12 ** 2 else None   # too far from any box: unsure
        if u["itype"] in HEADER_TYPES:
            continue                       # running header/footer
        kept.append(u)
    for idx, typ, (a, b_, c, d) in boxes:
        if typ in FIGURE_TYPES:
            kept.append(dict(page=page.number, bbox=(a, b_, c, d), text="", size=0,
                             bold=False, kind="figure", item=idx, itype=typ,
                             body=None, blk=(a, c)))
    return kept


# ---------------------------------------------------------------- reading ---
def _norm_zone(t):
    return re.sub(r"\d+", "#", t.lower().strip())


# lines in the header/footer zone that look like these are never dropped as headers
ZONE_KEEP = re.compile(
    "|".join(PATTERNS[n] for n in ("word", "dotted", "paren", "bracket"))
    + r"|^\s*(?:Solution|Answer|Ans)\s*[:.]", re.I)


def find_repeated_headers(raw_pages, pages, doc):
    """Texts that repeat in the top/bottom 10% of many pages = running headers/footers."""
    zone = Counter()
    for pno in pages:
        H = doc[pno].rect.height
        for b in raw_pages[pno]:
            for ln in b.get("lines", []):
                if ln["bbox"][3] < 0.10 * H or ln["bbox"][1] > 0.90 * H:
                    t = "".join(sp["text"] for sp in ln["spans"]).strip()
                    if t:
                        zone[_norm_zone(t)] += 1
    min_rep = max(3, int(0.15 * len(pages)))
    return {t for t, c in zone.items() if c >= min_rep}


def read_blocks(doc, pages, margin, layout=None):
    """Return flat list of LINE units: page, bbox, text, size, bold, kind, col."""
    units = []
    sizes = []
    raw_pages = {pno: doc[pno].get_text("dict")["blocks"] for pno in pages}
    repeated = find_repeated_headers(raw_pages, pages, doc)
    for pno in pages:
        page = doc[pno]
        W, H = page.rect.width, page.rect.height
        raw = raw_pages[pno]
        page_units = []
        page_sizes = []
        for b in raw:
            bx0, by0, bx1, by1 = b["bbox"]
            if by1 < margin * H or by0 > (1 - margin) * H:
                continue  # header / footer zone
            if b["type"] == 0:
                for ln in b["lines"]:
                    spans = [sp for sp in ln["spans"] if sp["text"].strip()]
                    text = "".join(sp["text"] for sp in ln["spans"]).strip()
                    if not text or re.fullmatch(r"\d{1,4}", text):
                        continue  # empty or bare page number
                    in_zone = ln["bbox"][3] < 0.10 * H or ln["bbox"][1] > 0.90 * H
                    if in_zone and _norm_zone(text) in repeated and not ZONE_KEEP.match(text):
                        continue  # running header / footer
                    size = max(sp["size"] for sp in spans)
                    bold = all((sp["flags"] & 16) or "bold" in sp["font"].lower()
                               for sp in spans)
                    for sp in spans:
                        sizes.extend([sp["size"]] * len(sp["text"]))
                        page_sizes.extend([sp["size"]] * len(sp["text"]))
                    page_units.append(dict(page=pno, bbox=tuple(ln["bbox"]), text=text,
                                           size=size, bold=bold, kind="text",
                                           base=spans[0]["origin"][1],
                                           blk=(bx0, bx1)))
            elif b["type"] == 1:
                page_units.append(dict(page=pno, bbox=(bx0, by0, bx1, by1), text="",
                                       size=0, bold=False, kind="image",
                                       blk=(bx0, bx1)))
        page_body = statistics.median(page_sizes) if page_sizes else None
        for u in page_units:
            u["body"] = page_body  # per-page, so slide pages and book pages both work
        if layout and pno in layout:
            page_units = apply_layout(page_units, page, layout[pno])
            for u in page_units:
                u["body"] = u.get("body") or page_body
            assign_columns(page_units, W)   # still needed to split columns for cropping
            # ...but reading order comes from LlamaParse's item order
            page_units.sort(key=lambda u: (u.get("item", 10 ** 6), u["bbox"][1], u["bbox"][0]))
        else:
            assign_columns(page_units, W)
        units.extend(page_units)
    body = statistics.median(sizes) if sizes else 10
    return units, body


def assign_columns(page_units, W):
    """Split a page into two columns only if substantial text lines sit in BOTH halves
    and few lines cross the middle (formula fragments must not fake a second column)."""
    lines = [u for u in page_units if u["kind"] == "text" and len(u["text"]) >= 20]
    left = [u for u in lines if u["bbox"][2] < 0.55 * W]
    right = [u for u in lines if u["bbox"][0] > 0.45 * W]
    cross = [u for u in lines if u["bbox"][0] < 0.45 * W and u["bbox"][2] > 0.55 * W]
    two_col = len(left) >= 3 and len(right) >= 3 and len(cross) <= 0.2 * len(lines)
    for u in page_units:
        x0, x1 = u["blk"]
        u["col"] = 1 if (two_col and x0 > 0.45 * W and (x1 - x0) < 0.55 * W) else 0
    page_units.sort(key=lambda u: (u["col"], u["bbox"][1], u["bbox"][0]))


def is_heading(u, body, anchor_rx=None):
    """Short line with larger font, or a short all-bold line without a full stop."""
    if u["kind"] != "text":
        return False
    if anchor_rx and anchor_rx.match(u["text"]):
        return False
    if u.get("itype") is not None:           # LlamaParse says what this is
        return u["itype"] == "heading"
    if len(u["text"]) > 90:
        return False
    ref = u.get("body") or body
    if u["size"] > 1.1 * ref:
        return True
    return u["bold"] and len(u["text"]) < 60 and not u["text"].rstrip().endswith((".", "?", ":"))


def section_flags(units, body, sections_rx):
    """For each unit: True if it lies inside a wanted section (or no filter given)."""
    if not sections_rx:
        return [True] * len(units)
    flags, inside = [], False
    for u in units:
        if is_heading(u, body):
            inside = bool(sections_rx.search(u["text"]))
        flags.append(inside)
    return flags


# ------------------------------------------------------------- detection ---
def last_int(num: str) -> int:
    return int(num.split(".")[-1])


def find_anchors(blocks, regex, eligible=None, rejected=None, lenient=False):
    """Indices of lines that start a question, with sequence validation.

    lenient (used for labelled questions like "Problem-12"): also accept a number
    that breaks the sequence if the NEXT match continues from it - this recovers a
    new chapter whose first label was missed."""
    rx = re.compile(regex, re.I)
    matches = []
    for i, b in enumerate(blocks):
        if b["kind"] != "text" or (eligible is not None and not eligible[i]):
            continue
        m = rx.match(b["text"])
        if m and m.group(1) != "0":          # "q0 is the start state" is not question 0
            matches.append((i, m.group(1), last_int(m.group(1)), b))
    anchors, prev = [], None
    for k, (i, numstr, n, b) in enumerate(matches):
        nxt = matches[k + 1][2] if k + 1 < len(matches) else None
        # accept the first anchor, a restart at 1, or a number 1-3 ahead of the
        # previous one (a small gap = a missed question, flagged in --report)
        if (prev is None or n == 1 or 0 < n - prev <= 3
                or (lenient and nxt is not None and nxt == n + 1)):
            anchors.append((i, numstr))
            prev = n
        elif rejected is not None:
            rejected.append((b["page"] + 1, numstr, b["text"][:50], prev))
    return anchors


PATTERN_WEIGHT = {"word": 1.5, "chapter": 0.4}   # labelled "Problem 3" beats "1.19 Heading"


def autodetect(blocks, eligible=None):
    best, best_score, best_n = None, 0, 0
    for name, rx in PATTERNS.items():
        n = len(find_anchors(blocks, rx, eligible, lenient=(name == "word")))
        score = n * PATTERN_WEIGHT.get(name, 1.0)
        if score > best_score:
            best, best_score, best_n = name, score, n
    return best, best_n


# --------------------------------------------------------------- cropping ---
def page_extents(blocks):
    """Text width (min x0, max x1) of every SINGLE-column page. Question crops are widened
    to it, because parts of a line (vector-drawn formulas) are neither text nor images
    and would otherwise be cut off at the right edge."""
    two_col = {u["page"] for u in blocks if u["col"] == 1}
    ext = {}
    for u in blocks:
        if u["kind"] != "text" or u["page"] in two_col:
            continue
        x0, _, x1, _ = u["bbox"]
        lo, hi = ext.get(u["page"], (x0, x1))
        ext[u["page"]] = (min(lo, x0), max(hi, x1))
    return ext


def segments_for(region, extent=None):
    """Group a region's blocks into (page, col) segments with union bboxes."""
    segs = {}
    for b in region:
        key = (b["page"], b["col"])
        x0, y0, x1, y1 = b["bbox"]
        y0 = b.get("ctop", y0)
        y1 = b.get("cbot", y1)
        if key in segs:
            s = segs[key]
            segs[key] = (min(s[0], x0), min(s[1], y0), max(s[2], x1), max(s[3], y1))
        else:
            segs[key] = (x0, y0, x1, y1)
    out = []
    for (pno, col), (x0, y0, x1, y1) in sorted(segs.items()):
        if extent and pno in extent:
            x0, x1 = min(x0, extent[pno][0]), max(x1, extent[pno][1])
        out.append((pno, col, (x0, y0, x1, y1)))
    return out


def row_start(blocks, i):
    """Index of the first unit on the same visual row as blocks[i] (same page and column).
    Units on one row can be sorted a hair apart (an inline formula image whose top is
    1pt higher than the text), so they must be grouped with the row's first unit."""
    a = blocks[i]
    j = i
    while j > 0:
        p = blocks[j - 1]
        if p["page"] != a["page"] or p["col"] != a["col"]:
            break
        overlap = min(a["bbox"][3], p["bbox"][3]) - max(a["bbox"][1], p["bbox"][1])
        smaller = min(a["bbox"][3] - a["bbox"][1], p["bbox"][3] - p["bbox"][1])
        if smaller > 0 and overlap >= 0.5 * smaller:
            j -= 1
        else:
            break
    return j


def clip_bottom(segs, nxt):
    """If the unit after this region starts above the region's lowest edge (e.g. a tall
    formula image reaching into the next line), cut the last segment just above it."""
    if not segs or nxt is None:
        return segs
    pno, col, (x0, y0, x1, y1) = segs[-1]
    if nxt["page"] == pno and nxt["col"] == col and nxt["bbox"][1] < y1:
        y1 = max(nxt["bbox"][1] - 0.5, y0 + 2)
        segs = segs[:-1] + [(pno, col, (x0, y0, x1, y1))]
    return segs


def render(doc, segs, zoom, padx=6, pady=1):
    images = []
    for pno, _, (x0, y0, x1, y1) in segs:
        page = doc[pno]
        rect = fitz.Rect(x0 - padx, y0 - pady, x1 + padx, y1 + pady) & page.rect
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect,
                              colorspace=fitz.csRGB, alpha=False)
        images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    if len(images) == 1:
        return images[0]
    w = max(i.width for i in images)
    h = sum(i.height for i in images)
    out = Image.new("RGB", (w, h), "white")
    y = 0
    for im in images:
        out.paste(im, (0, y))
        y += im.height
    return out



# ------------------------------------------------------- checks / sheets ---
def make_report(records, rejected):
    """Print sanity checks so you know which crops to look at."""
    print("\n=== REPORT ===")
    runs, cur = [], []
    for r in records:
        n = last_int(r["number"])
        if cur and n <= last_int(cur[-1]["number"]):  # numbering restarted
            runs.append(cur)
            cur = []
        cur.append(r)
    if cur:
        runs.append(cur)
    print("numbering runs (first-last, starting page):")
    for run in runs:
        nums = [last_int(r["number"]) for r in run]
        missing = sorted(set(range(nums[0], nums[-1] + 1)) - set(nums))
        note = f"  <-- MISSING {missing}" if missing else ""
        print(f"  {run[0]['number']}-{run[-1]['number']}  ({len(run)} q, p{run[0]['pages'][0]}){note}")
    if rejected:
        print("\nMATCHED BUT REJECTED (out of sequence -> a question may be missing/merged):")
        for page, num, txt, prev in rejected:
            print(f"  p{page}: '{txt}'  (found {num}, expected {prev + 1})")
    flags = []
    for r in records:
        why = []
        if len(r["pages"]) > 1:
            why.append("spans pages")
        if len(r["text"]) < 20:
            why.append("very short text")
        if len(r["text"]) > 1500:
            why.append("very long text")
        if len(r["segments"]) > 3:
            why.append("many segments")
        if why:
            flags.append((r["id"], r["number"], ", ".join(why)))
    print(f"\nflagged crops to check by eye: {len(flags)}")
    for f in flags:
        print(f"  {f[0]}  (q{f[1]}): {f[2]}")


def contact_sheets(records, out, per_sheet=20, cols=4, tile_w=420):
    """Tile all crops into a few images so you can check 20 at a glance."""
    from PIL import ImageDraw
    paths = []
    for s0 in range(0, len(records), per_sheet):
        chunk = records[s0:s0 + per_sheet]
        tiles = []
        for r in chunk:
            im = Image.open(r["image"]).convert("RGB")
            im.thumbnail((tile_w, 400))  # keeps aspect ratio, never upscales
            tile = Image.new("RGB", (tile_w + 8, im.height + 26), "white")
            ImageDraw.Draw(tile).text((4, 4), f"q{r['number']}  p{r['pages'][0]}", fill="red")
            tile.paste(im, (4, 22))
            tiles.append(tile)
        rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
        row_h = [max(t.height for t in row) for row in rows]
        sheet = Image.new("RGB", ((tile_w + 8) * cols, sum(row_h)), (230, 230, 230))
        y = 0
        for row, h in zip(rows, row_h):
            for c, t in enumerate(row):
                sheet.paste(t, (c * (tile_w + 8), y))
            y += h
        p = out / f"contact_sheet_{s0 // per_sheet + 1}.png"
        sheet.save(p)
        paths.append(p)
    return paths

# ------------------------------------------------------------------ main ---
def parse_pages(spec, n):
    if not spec:
        return list(range(n))
    a, _, b = spec.partition("-")
    a = int(a) - 1
    b = int(b) if b else a + 1
    return list(range(max(a, 0), min(b, n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--out", default="out")
    ap.add_argument("--pages", help="1-based range, e.g. 10-25")
    ap.add_argument("--pattern", help="custom regex with ONE capture group for the number")
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--margin", type=float, default=0.03,
                    help="fraction of page height ignored at top/bottom (headers/footers)")
    ap.add_argument("--sections",
                    help="regex of section headings to extract from, "
                         "e.g. 'Review Questions|Problems|Exercises'")
    ap.add_argument("--llamaparse", action="store_true",
                    help="use LlamaParse for page layout (headings, figures, tables, reading "
                         "order); PyMuPDF still reads the text and crops")
    ap.add_argument("--tier", default="fast",
                    help="LlamaParse tier: fast (cheapest), cost_effective, agentic, agentic_plus")
    ap.add_argument("--max-llama-pages", type=int, default=40,
                    help="safety limit on pages sent to LlamaParse (it costs credits); "
                         "raise it deliberately")
    ap.add_argument("--layout",
                    help="layout JSON cache (default: <out>/layout.json). Reused if it exists, "
                         "so you only pay for LlamaParse once per book; delete it to refetch")
    ap.add_argument("--debug-page", type=int,
                    help="print every line the script sees on this PDF page (1-based) and exit")
    ap.add_argument("--solution-regex", default=r"^\s*(?:Solution|Answer|Ans)\s*[:.]",
                    help="a line starting like this ends the QUESTION; what follows is saved "
                         "as the solution (separate image). Use '' to disable")
    ap.add_argument("--report", action="store_true",
                    help="print sanity checks (gaps, out-of-sequence matches, odd crops)")
    ap.add_argument("--sheet", action="store_true",
                    help="write contact_sheet_N.png files to eyeball many crops at once")
    ap.add_argument("--max-pages", type=int, default=3,
                    help="safety cap: max pages one question may span")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    book = Path(args.pdf).stem
    doc = fitz.open(args.pdf)
    pages = parse_pages(args.pages, len(doc))

    layout = None
    layout_path = Path(args.layout) if args.layout else out / "layout.json"
    if args.llamaparse or args.layout:
        if layout_path.exists():
            layout = load_layout(layout_path)
            print(f"layout: loaded {layout_path} ({len(layout)} pages)")
        elif args.llamaparse and len(pages) > args.max_llama_pages:
            raise SystemExit(
                f"Refusing to send {len(pages)} pages to LlamaParse (limit "
                f"{args.max_llama_pages}) - it costs credits. Use --pages 75-90 to pick the "
                f"exercise pages, or raise --max-llama-pages.")
        elif args.llamaparse:
            print(f"layout: sending {len(pages)} pages to LlamaParse (tier={args.tier}) ...")
            try:
                layout = fetch_layout(args.pdf, pages, args.tier)
                json.dump(layout, open(layout_path, "w", encoding="utf-8"))
                print(f"layout: got {len(layout)} pages, saved to {layout_path}")
            except Exception as e:  # out of credits (402), bad key, network, ...
                print(f"layout: LlamaParse failed ({type(e).__name__}: {str(e)[:150]})")
                print("layout: continuing with PyMuPDF only. Try --tier fast, fewer --pages, "
                      "or check your credits on the LlamaCloud billing page.")
                layout = None
        else:
            raise SystemExit(f"layout file not found: {layout_path}")
        missing = [p + 1 for p in pages if layout and p not in layout]
        if missing:
            print(f"layout: no layout for {len(missing)} pages -> PyMuPDF-only for those "
                  f"(e.g. {missing[:5]})")

    blocks, body = read_blocks(doc, pages, args.margin, layout)
    sec_rx = re.compile(args.sections, re.I) if args.sections else None
    eligible = section_flags(blocks, body, sec_rx)
    if args.debug_page:
        rxs = {n: re.compile(r, re.I) for n, r in PATTERNS.items()}
        print(f"page {args.debug_page}: legend  H=heading  A=looks like question start  "
              f"S=inside wanted section  c=column")
        for i, u in enumerate(blocks):
            if u["page"] + 1 != args.debug_page:
                continue
            tags = ("H" if is_heading(u, body) else "-") + \
                   ("A" if u["kind"] == "text" and any(r.match(u["text"]) for r in rxs.values()) else "-") + \
                   ("S" if eligible[i] else "-")
            x0, y0, x1, y1 = [round(v) for v in u["bbox"]]
            print(f"{tags} c{u['col']} size={u['size']:.1f} (page body {u.get('body') or 0:.1f})"
                  f"{' bold' if u['bold'] else ''} y={y0}-{y1} x={x0}-{x1} | "
                  f"item={u.get('item')}:{u.get('itype')} "
                  f"{u['kind']}: {u['text'][:70]}")
        raise SystemExit(0)
    if args.pattern:
        regex, name = args.pattern, "custom"
        count = len(find_anchors(blocks, regex, eligible, lenient=(name == "word")))
    else:
        name, count = autodetect(blocks, eligible)
        regex = PATTERNS.get(name)
    if not regex or count == 0:
        raise SystemExit("No question numbering detected. Try --pattern.")
    print(f"numbering style: {name}  ({count} questions found)  body font ~{body:.1f}pt")

    rejected = []
    anchors = find_anchors(blocks, regex, eligible, rejected, lenient=(name == "word"))
    anchor_rx = re.compile(regex, re.I)
    sol_rx = re.compile(args.solution_regex, re.I) if args.solution_regex else None
    extents = page_extents(blocks)
    records = []
    for k, (start, number) in enumerate(anchors):
        # a question's first row can start with units sorted just before its number
        # line (e.g. a formula image 1pt higher) -> they belong to THIS question
        es = row_start(blocks, start)
        end = row_start(blocks, anchors[k + 1][0]) if k + 1 < len(anchors) else len(blocks)
        region = [blocks[j] for j in range(es, start + 1)]
        last = start
        for j in range(start + 1, end):
            b = blocks[j]
            # a heading ends the question -- except right after a bare number
            # ("1." on its own line), where the next line is the question text
            bare = len(blocks[start]["text"]) <= 6 and j == start + 1
            if not bare and is_heading(b, body, anchor_rx):
                break
            if b["page"] - blocks[start]["page"] >= args.max_pages:
                break
            region.append(b)
            last = j

        last_all = last
        sol_region = []
        if sol_rx:
            for i in range(1, len(region)):          # never the question's own first line
                u = region[i]
                if u["kind"] == "text" and sol_rx.match(u["text"]):
                    # take along the units of the Solution's own row (e.g. a formula image)
                    cut = max(row_start(blocks, es + i), start + 1)
                    i_cut = cut - es
                    sol_region = region[i_cut:]
                    region = region[:i_cut]
                    last = es + i_cut - 1
                    break

        # tightly spaced lines: if a neighbouring line's box overlaps ours,
        # cut at the text baseline so its descenders/ascenders don't show up
        first_u, last_u = region[0], blocks[last]
        if es > 0:
            prev = blocks[es - 1]
            if (prev["kind"] == "text" and first_u["kind"] == "text"
                    and prev["page"] == first_u["page"] and prev["col"] == first_u["col"]
                    and prev["bbox"][3] > first_u["bbox"][1] - 1):
                first_u["ctop"] = max(first_u["bbox"][1],
                                      first_u["base"] - 0.8 * first_u["size"])
        if last + 1 < len(blocks):
            nxt = blocks[last + 1]
            if (nxt["kind"] == "text" and last_u["kind"] == "text"
                    and nxt["page"] == last_u["page"] and nxt["col"] == last_u["col"]
                    and nxt["bbox"][1] < last_u["bbox"][3] + 1):
                last_u["cbot"] = min(last_u["bbox"][3],
                                     last_u["base"] + 0.3 * last_u["size"])

        segs = clip_bottom(segments_for(region, extents),
                           blocks[last + 1] if last + 1 < len(blocks) else None)
        img = render(doc, segs, args.zoom)
        qid = f"{book}_q{k + 1:04d}"
        img_path = out / "images" / f"{qid}.png"
        img.save(img_path)
        sol_img_path, sol_text, sol_pages = None, "", []
        if sol_region:
            ssegs = clip_bottom(segments_for(sol_region, extents),
                                blocks[last_all + 1] if last_all + 1 < len(blocks) else None)
            sol_img_path = out / "images" / f"{qid}_solution.png"
            render(doc, ssegs, args.zoom).save(sol_img_path)
            sol_text = re.sub(r"-\n(\w)", r"\1", "\n".join(b["text"] for b in sol_region if b["text"]))
            sol_pages = sorted({s_[0] + 1 for s_ in ssegs})
        records.append(dict(
            id=qid, book=book, number=number,
            solution_text=sol_text, solution_pages=sol_pages,
            solution_image=str(sol_img_path) if sol_img_path else None,
            pages=sorted({s[0] + 1 for s in segs}),
            text=re.sub(r"-\n(\w)", r"\1",
                        "\n".join(b["text"] for b in region if b["text"])),
            image=str(img_path),
            segments=[dict(page=s[0] + 1, col=s[1], bbox=[round(v, 1) for v in s[2]])
                      for s in segs],
        ))

    with open(out / "questions.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} questions -> {out}/questions.jsonl and images/")
    if args.report:
        make_report(records, rejected)
    if args.sheet:
        for p in contact_sheets(records, out):
            print("contact sheet:", p)


if __name__ == "__main__":
    main()