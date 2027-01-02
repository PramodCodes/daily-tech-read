"""Turns the saved news into a small website: one page per day, with the newest day as the home page.

Run:
  python build_site.py                    (reads local.db, writes the pages to _site/)
  NEWS_DB=news.db python build_site.py    (reads the database of the daily website job)

The pages are plain HTML files, so any free static host can serve them.
"""
import shutil
import sys
from datetime import date
from html import escape

import database
from common import FOLDER

SITE_FOLDER = FOLDER / "_site"  # Git ignores it, because it can always be built again
SITE_NAME = "Daily Tech Read"

# Titles and summaries come from other websites, so every value is escaped before it goes in.
# The Content-Security-Policy line also stops the page from running any script.
PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>{title}</title>
<meta name="description" content="The AI stories worth reading, picked every day.">
<style>
:root {{ color-scheme: light dark; --text: #1d2433; --soft: #5b6475; --line: #dfe3ea; --back: #fff; --link: #0b57d0; --pick: #8a5a00; }}
@media (prefers-color-scheme: dark) {{
  :root {{ --text: #e6e9ef; --soft: #a3acbc; --line: #323a48; --back: #141821; --link: #8ab4f8; --pick: #f0c060; }}
}}
body {{ max-width: 42rem; margin: 0 auto; padding: 2rem 1.25rem 4rem; background: var(--back); color: var(--text);
  font: 1.05rem/1.6 system-ui, sans-serif; overflow-wrap: anywhere; }}
a {{ color: var(--link); }}
header a {{ color: inherit; text-decoration: none; font-weight: 700; }}
h1 {{ margin: .25rem 0 1.5rem; font-size: 1.8rem; line-height: 1.25; }}
h2 {{ margin: 0; font-size: 1.15rem; line-height: 1.4; }}
article {{ padding: 1.25rem 0; border-top: 1px solid var(--line); }}
article p {{ margin: .4rem 0 0; }}
.soft {{ color: var(--soft); font-size: .9rem; }}
.pick {{ color: var(--pick); font-size: .9rem; font-weight: 600; }}
nav {{ margin-top: 2rem; padding-top: 1.25rem; border-top: 1px solid var(--line); }}
nav ul {{ margin: .5rem 0 0; padding-left: 1.25rem; }}
</style>
</head>
<body>
<header><a href="index.html">{site}</a></header>
<main>
<h1>{heading}</h1>
{stories}
</main>
<nav>
<h2>All days</h2>
<ul>
{days}
</ul>
</nav>
</body>
</html>
"""


def long_date(day: str) -> str:
    """Write "2027-01-02" as "Saturday, 2 January 2027"."""
    when = date.fromisoformat(day)
    return f"{when:%A}, {when.day} {when:%B %Y}"


def story_html(item: database.Item) -> str:
    """One story as HTML. Notes are left out, because they are personal."""
    title = escape(item.title)
    # Only web links become clickable, so a "javascript:" link can't do anything
    if item.url.lower().startswith(("https://", "http://")):
        title = f'<a href="{escape(item.url)}" rel="noopener">{title}</a>'
    lines = ["<article>"]
    if item.top_pick:
        lines.append('<p class="pick">★ Top pick</p>')
    lines.append(f"<h2>{title}</h2>")
    if item.summary:
        lines.append(f"<p>{escape(item.summary)}</p>")
    lines.append(f'<p class="soft">{escape(", ".join(item.sources))}</p>')
    return "\n".join(lines + ["</article>"])


def page_html(day: str, items: list, days: list) -> str:
    """The whole page of one day, with its top picks first."""
    stories = sorted(items, key=lambda item: not item.top_pick)  # the saved order stays within each group
    return PAGE.format(
        title=f"{SITE_NAME}: {long_date(day)}", site=SITE_NAME, heading=long_date(day),
        stories="\n".join(story_html(item) for item in stories),
        days="\n".join(f'<li><a href="{other}.html">{long_date(other)}</a></li>' for other in days))


def build() -> int:
    """Write every page again and return how many days there are. Writes nothing if no news is saved."""
    with database.open_db(read_only=True) as db:
        days = [row["day"] for row in db.execute("SELECT DISTINCT day FROM items ORDER BY day DESC")]
        pages = {day: page_html(day, database.get_day(db, day), days) for day in days}
    if not days:
        return 0
    shutil.rmtree(SITE_FOLDER, ignore_errors=True)  # so a deleted day doesn't stay online
    SITE_FOLDER.mkdir()
    for day, page in pages.items():
        (SITE_FOLDER / f"{day}.html").write_text(page, encoding="utf-8")
    (SITE_FOLDER / "index.html").write_text(pages[days[0]], encoding="utf-8")
    return len(days)


if __name__ == "__main__":
    count = build()
    if not count:
        sys.exit(f"No news is saved in {database.DB_FILE.name} yet. Run agent.py first, then try again.")
    print(f"Built {count} day(s) from {database.DB_FILE.name}. Open {SITE_FOLDER / 'index.html'} to look.")
