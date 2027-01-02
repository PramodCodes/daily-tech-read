"""The SQLite database with the saved news. Only mcp_server.py uses it.

It is one file, local.db unless NEWS_DB names another one. NEWS_DB can be set in the
environment, or in .env when agent.py starts the server.
Values always go into SQL through "?" or ":name", so text from websites can never run as SQL.
"""
import json
import os
import sqlite3
import sys
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from common import FOLDER, normalize_url

DB_FILE = FOLDER / (os.getenv("NEWS_DB") or "local.db")
OLD_DIGESTS = FOLDER / "digests"  # Markdown files from before the database

TABLE = """
CREATE TABLE items (
    id         INTEGER PRIMARY KEY,
    day        TEXT NOT NULL,               -- the day it was first saved, like "2026-12-27"
    title      TEXT NOT NULL,
    url        TEXT NOT NULL,               -- the link as shown
    url_key    TEXT NOT NULL UNIQUE,        -- cleaned link, so a story is stored only once
    sources    TEXT NOT NULL DEFAULT '[]',  -- JSON list, like ["Hacker News", "GitHub"]
    summary    TEXT NOT NULL DEFAULT '',
    top_pick   INTEGER NOT NULL DEFAULT 0,  -- 0 or 1
    notes      TEXT NOT NULL DEFAULT '[]',  -- JSON list
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)
"""


@dataclass
class Item:
    """One news item, as a tool returned it and as it is saved in the database."""
    title: str
    url: str = ""
    sources: list = field(default_factory=list)
    summary: str = ""
    top_pick: bool = False
    notes: list = field(default_factory=list)
    day: str = ""  # empty until it is saved


@contextmanager
def open_db(read_only: bool = False):
    """Open the database for one `with` block. Saves everything at the end, or nothing if an error happens.

    The first time, it creates the table and copies the items from the old Markdown files.
    With read_only, SQLite itself refuses every change.
    """
    db = sqlite3.connect(DB_FILE, isolation_level=None)  # None: this function controls the transaction
    db.row_factory = sqlite3.Row
    try:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name = 'items'").fetchone():
            db.execute(TABLE)
            import_old_digests(db)
        if read_only:
            db.execute("COMMIT")
            db.execute("PRAGMA query_only = ON")
            db.execute("BEGIN")
        yield db
        db.execute("COMMIT")
    finally:
        db.close()  # without a COMMIT, SQLite undoes the changes


def key(url: str) -> str:
    """The form of a link that is used to compare links."""
    return normalize_url(url)


def to_item(row: sqlite3.Row) -> Item:
    """Turn a row of the table into an Item."""
    return Item(title=row["title"], url=row["url"], sources=json.loads(row["sources"]), summary=row["summary"],
                top_pick=bool(row["top_pick"]), notes=json.loads(row["notes"]), day=row["day"])


def get_day(db, day: str) -> list:
    """Return the items of one day, in the order they were saved."""
    return [to_item(row) for row in db.execute("SELECT * FROM items WHERE day = ? ORDER BY id", (day,))]


def last_days(db) -> list:
    """Return the last 5 days that have items."""
    return [row["day"] for row in db.execute("SELECT DISTINCT day FROM items ORDER BY day DESC LIMIT 5")]


def find(db, url: str) -> Item | None:
    """Return the item with this link, or None."""
    row = db.execute("SELECT * FROM items WHERE url_key = ?", (key(url),)).fetchone()
    return to_item(row) if row else None


def insert(db, item: Item, day: str):
    """Add a new item."""
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    db.execute(
        "INSERT INTO items (day, title, url, url_key, sources, summary, top_pick, notes, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (day, item.title, item.url, key(item.url), json.dumps(item.sources, ensure_ascii=False), item.summary,
         item.top_pick, json.dumps(item.notes, ensure_ascii=False), now, now))


def update(db, item: Item):
    """Store the sources, top pick and notes of an item that is already saved."""
    db.execute("UPDATE items SET sources = ?, top_pick = ?, notes = ?, updated_at = ? WHERE url_key = ?",
               (json.dumps(item.sources, ensure_ascii=False), item.top_pick,
                json.dumps(item.notes, ensure_ascii=False),
                datetime.now().astimezone().isoformat(timespec="seconds"), key(item.url)))


def delete(db, item: Item):
    """Remove an item."""
    db.execute("DELETE FROM items WHERE url_key = ?", (key(item.url),))


def save(db, items: list, day: str) -> dict:
    """Save items for a day without duplicates. Returns how many were added, merged or already there.

    Same link or same title on the same day: the saved item stays and takes over the new
    one's sources and top pick. Saved on an earlier day: the old item stays as it is.
    """
    added, merged, earlier = 0, 0, []
    for item in items:
        old = find(db, item.url) or next(
            (saved for saved in get_day(db, day)
             if " ".join(saved.title.lower().split()) == " ".join(item.title.lower().split())), None)
        if old is None:
            insert(db, item, day)
            added += 1
        elif old.day != day:
            earlier.append({"title": old.title, "day": old.day})
        else:
            old.sources += [source for source in item.sources if source not in old.sources]
            old.top_pick = old.top_pick or item.top_pick
            update(db, old)
            merged += 1
    return {"added": added, "duplicates": merged, "saved_on_earlier_days": earlier}


# ============================================================
# Copying the old Markdown files - happens once, in a new database
# ============================================================
def read_digest(path: Path) -> list:
    """Read the items of one old results file."""
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            items.append(Item(title=title.lstrip("⭐ "), top_pick=title.startswith("⭐")))
        elif not items or not line.strip():
            continue
        elif line.startswith("- Link:"):
            items[-1].url = line[7:].strip()
        elif line.startswith("- Sources:"):
            items[-1].sources = [s.strip() for s in line[10:].split(",") if s.strip()]
        elif line.startswith("- Summary:"):
            items[-1].summary = line[10:].strip()
        else:
            items[-1].notes.append(line.strip().removeprefix("- Note: "))  # lines added by hand
    return items


def import_old_digests(db):
    """Copy every item with a link from the old files, oldest day first. The files are not changed."""
    count = 0
    for path in sorted(OLD_DIGESTS.glob("????-??-??.md")):
        for item in read_digest(path):
            if not item.url:
                continue
            count += save(db, [item], path.stem)["added"]
            # If the story was already copied, keep the notes from this copy too
            saved = find(db, item.url)
            if saved and set(item.notes) - set(saved.notes):
                saved.notes += [note for note in item.notes if note not in saved.notes]
                update(db, saved)
    if count:
        print(f"  [copied {count} items from {OLD_DIGESTS.name}/ into {DB_FILE.name}]", file=sys.stderr)
