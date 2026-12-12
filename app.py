"""
OpenQuestionBank - search page.

Run from the project folder (the one containing bank.db and out/):
    pip install streamlit
    streamlit run app.py
"""
import os
import sqlite3
from pathlib import Path

import streamlit as st

from question_db import search_db

DB = os.environ.get("QBANK_DB", "bank.db")

st.set_page_config(page_title="OpenQuestionBank", layout="wide")
st.title("OpenQuestionBank")

if not Path(DB).exists():
    st.error(f"Database '{DB}' not found. Run this from the project folder, "
             "or build it first with:  python question_db.py build ...")
    st.stop()

con = sqlite3.connect(DB, check_same_thread=False)

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    books = [r[0] for r in con.execute("SELECT DISTINCT book FROM questions ORDER BY book")]
    book = st.selectbox("Book", ["All books"] + books)
    book_arg = None if book == "All books" else book

    rows = con.execute(
        "SELECT chapter FROM questions WHERE (? IS NULL OR book = ?) "
        "GROUP BY chapter ORDER BY MIN(page)", (book_arg, book_arg)).fetchall()
    chapters = [r[0] for r in rows if r[0]]
    chapter = st.selectbox("Chapter", ["All chapters"] + chapters)
    chapter_arg = None if chapter == "All chapters" else chapter

    limit = st.slider("Max results", 5, 50, 10)
    total = con.execute("SELECT COUNT(*) FROM questions").fetchone()[0]
    st.caption(f"{total} questions in the bank")

# ----------------------------------------------------------------- search ---
query = st.text_input("Search questions", placeholder="e.g. load value into SPL register")

if query.strip():
    results = search_db(con, query, limit, book_arg, chapter_arg)
    heading = f"{len(results)} result(s) for '{query}'"
else:
    # no query: browse in book order
    sql = ("SELECT id, book, number, chapter, section, page, text, image, 0 "
           "FROM questions WHERE (? IS NULL OR book = ?) "
           "AND (? IS NULL OR chapter = ?) ORDER BY book, page, CAST(number AS INTEGER) LIMIT ?")
    results = con.execute(sql, (book_arg, book_arg, chapter_arg, chapter_arg, limit)).fetchall()
    heading = f"Browsing (first {len(results)})"

st.subheader(heading)

if not results:
    st.info("No matches. Try fewer or different words, or set Chapter to 'All chapters'.")

for qid, bk, num, chap, sec, page, text, image, score in results:
    where = " > ".join(x for x in (chap, sec) if x)
    st.markdown(f"**{bk}** · question {num} · PDF page {page}" + (f" · {where}" if where else ""))
    if image and Path(image).exists():
        st.image(image, width=760)
    else:
        st.warning(f"Image not found: {image}")
    with st.expander("Show extracted text"):
        st.text(text)
    st.divider()