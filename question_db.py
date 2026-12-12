#!/usr/bin/env python3
"""
Question database: load extracted questions into SQLite (full-text search, no LLM)
and search them.

  # 1) load a book (repeat for each book; re-running a book replaces it)
  python question_db.py build --pdf "data/pdfs/EBook.pdf" \
         --questions out/ebook_full/questions.jsonl --db bank.db

  # 2) search
  python question_db.py search "load value into SPL register"
  python question_db.py search "SRAM" -n 10 --chapter "memory"
  python question_db.py search "add registers" --open      # opens the top image (Windows)

  # 3) overview
  python question_db.py stats
"""
import argparse
import json
import os
import re
import sqlite3
from pathlib import Path


# ----------------------------------------------------------------- build ---
def toc_lookup(pdf_path):
    """Return f(page_number) -> (chapter, section) from the PDF's own bookmarks."""
    import pymupdf as fitz
    toc = fitz.open(pdf_path).get_toc()  # [[level, title, page], ...] in document order

    def lookup(page):
        chapter = section = ""
        for level, title, pg in toc:
            if pg > page:
                break
            if level == 1:
                chapter, section = title.strip(), ""
            elif level in (2, 3):
                section = title.strip()
        return chapter, section

    return lookup, len(toc)


def chapters_file_lookup(path):
    """chapters.txt lines:  <PDF page number> <chapter title>   (# starts a comment)"""
    entries = []
    for line in open(path, encoding="utf-8"):
        m = re.match(r"^\s*(\d+)\s+(.+?)\s*$", line)
        if m and not line.lstrip().startswith("#"):
            entries.append((int(m.group(1)), m.group(2)))
    entries.sort()

    def lookup(page):
        chapter = ""
        for pg, title in entries:
            if pg > page:
                break
            chapter = title
        return chapter, ""

    return lookup, len(entries)


def candidates(args):
    """Guess chapter start pages: pages whose top has a much larger font than the body."""
    import statistics
    import pymupdf as fitz
    doc = fitz.open(args.pdf)
    sizes = []
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for sp in ln["spans"]:
                    sizes.extend([sp["size"]] * len(sp["text"]))
    body = statistics.median(sizes) if sizes else 10
    found, last_title = [], None
    for i, page in enumerate(doc):
        H = page.rect.height
        lines = []
        for b in page.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                spans = [sp for sp in ln["spans"] if sp["text"].strip()]
                text = "".join(sp["text"] for sp in ln["spans"]).strip()
                if not spans or ln["bbox"][1] > 0.4 * H or not (3 <= len(text) <= 90):
                    continue
                size = max(sp["size"] for sp in spans)
                if size >= args.factor * body and not re.fullmatch(r"[\d\s.]+", text):
                    lines.append((size, ln["bbox"][1], text))
        if not lines:
            continue
        top = max(l[0] for l in lines)
        title = " ".join(t for sz, y, t in sorted(lines, key=lambda l: l[1]) if sz >= top - 1)
        if title != last_title:           # skip pages repeating the same running header
            found.append((i + 1, title))
        last_title = title
    out = Path(args.out)
    with open(out, "w", encoding="utf-8") as f:
        f.write("# PDF page number, then chapter title. Edit freely: delete wrong lines, fix names.\n")
        for pg, t in found:
            f.write(f"{pg} {t}\n")
    print(f"body font ~{body:.1f}pt; {len(found)} candidate chapter pages written to {out}")
    for pg, t in found[:40]:
        print(f"  {pg:>4}  {t}")
    print("Edit that file, then run build with  --chapters", out)


def build(args):
    con = sqlite3.connect(args.db)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS questions(
            id TEXT PRIMARY KEY, book TEXT, number TEXT, chapter TEXT, section TEXT,
            page INTEGER, pages TEXT, text TEXT, image TEXT);
        CREATE VIRTUAL TABLE IF NOT EXISTS q_fts USING fts5(
            id UNINDEXED, book UNINDEXED, text, chapter, section,
            tokenize = 'porter unicode61');
    """)
    rows = [json.loads(l) for l in open(args.questions, encoding="utf-8") if l.strip()]
    if not rows:
        raise SystemExit("no questions in " + args.questions)

    lookup, n_toc = (None, 0)
    if args.chapters:
        lookup, n_toc = chapters_file_lookup(args.chapters)
        print(f"chapters file: {n_toc} chapters from {args.chapters}")
    elif args.pdf:
        lookup, n_toc = toc_lookup(args.pdf)
        print(f"PDF bookmarks found: {n_toc}" +
              ("" if n_toc else "  (none -> chapters left empty; run the 'chapters' command)"))

    book = rows[0]["book"]
    con.execute("DELETE FROM questions WHERE book = ?", (book,))
    con.execute("DELETE FROM q_fts WHERE book = ?", (book,))
    for r in rows:
        page = r["pages"][0]
        chapter, section = lookup(page) if lookup else ("", "")
        con.execute("INSERT INTO questions VALUES (?,?,?,?,?,?,?,?,?)",
                    (r["id"], r["book"], r["number"], chapter, section, page,
                     ",".join(map(str, r["pages"])), r["text"], r["image"]))
        con.execute("INSERT INTO q_fts(id, book, text, chapter, section) VALUES (?,?,?,?,?)",
                    (r["id"], r["book"], r["text"], chapter, section))
    con.commit()
    print(f"loaded {len(rows)} questions from '{book}' into {args.db}")
    stats(argparse.Namespace(db=args.db))


# ---------------------------------------------------------------- search ---
def fts_query(q, mode="AND"):
    tokens = re.findall(r"\w+", q.lower())
    if not tokens:
        return None
    return f" {mode} ".join(f'"{t}"*' for t in tokens)


def search_db(con, q, n=5, book=None, chapter=None):
    for mode in ("AND", "OR"):          # strict first, then loosen if nothing found
        fq = fts_query(q, mode)
        if not fq:
            return []
        sql = """SELECT q.id, q.book, q.number, q.chapter, q.section, q.page, q.text, q.image,
                        bm25(q_fts, 0, 0, 1.0, 0.6, 0.4) AS score
                 FROM q_fts JOIN questions q ON q.id = q_fts.id
                 WHERE q_fts MATCH ?"""
        params = [fq]
        if book:
            sql += " AND q.book = ?"
            params.append(book)
        if chapter:
            sql += " AND (q.chapter LIKE ? OR q.section LIKE ?)"
            params += [f"%{chapter}%", f"%{chapter}%"]
        sql += " ORDER BY score LIMIT ?"
        params.append(n)
        rows = con.execute(sql, params).fetchall()
        if rows:
            return rows
    return []


def search(args):
    con = sqlite3.connect(args.db)
    rows = search_db(con, args.query, args.n, args.book, args.chapter)
    if not rows:
        print("no matches")
        return
    for i, (qid, book, num, chap, sec, page, text, image, score) in enumerate(rows, 1):
        where = " > ".join(x for x in (chap, sec) if x) or "(no chapter)"
        print(f"\n[{i}] {book}  q{num}  PDF p{page}   {where}")
        print("    " + " ".join(text.split())[:160])
        print("    image:", image)
    if args.open and hasattr(os, "startfile"):
        os.startfile(rows[0][7])       # Windows: open the top result's image


def stats(args):
    con = sqlite3.connect(args.db)
    total = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    print(f"\n{total} questions in {args.db}")
    for book, chapter, n in con.execute(
            "SELECT book, chapter, COUNT(*) FROM questions GROUP BY book, chapter "
            "ORDER BY MIN(page)"):
        print(f"  {book} | {chapter or '(no chapter)'}: {n}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="load a book's questions.jsonl into the database")
    b.add_argument("--questions", required=True)
    b.add_argument("--pdf", help="the book's PDF, used to read chapter names from its bookmarks")
    b.add_argument("--chapters", help="chapters.txt (page + title per line); overrides PDF bookmarks")
    b.add_argument("--db", default="bank.db")
    b.set_defaults(fn=build)

    c = sub.add_parser("chapters", help="guess chapter start pages into a file you can edit")
    c.add_argument("--pdf", required=True)
    c.add_argument("--out", default="chapters.txt")
    c.add_argument("--factor", type=float, default=1.5,
                   help="how many times bigger than body text a chapter title must be")
    c.set_defaults(fn=candidates)

    s = sub.add_parser("search", help="full-text search")
    s.add_argument("query")
    s.add_argument("-n", type=int, default=5)
    s.add_argument("--book")
    s.add_argument("--chapter", help="substring of chapter/section name")
    s.add_argument("--db", default="bank.db")
    s.add_argument("--open", action="store_true", help="open the top result's image")
    s.set_defaults(fn=search)

    t = sub.add_parser("stats", help="show what is in the database")
    t.add_argument("--db", default="bank.db")
    t.set_defaults(fn=stats)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()