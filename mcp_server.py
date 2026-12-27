"""
Daily Tech Read - the MCP server
It owns every tool the agent uses: internet, daily file (create, read, update, delete) and dashboard.

agent.py starts it for you. To let another MCP client use it:
  python mcp_server.py               every tool, deleting asks for approval
  python mcp_server.py --read-only   tools that change data are refused
"""
import argparse
import asyncio
import inspect
import re
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from pathlib import Path

import feedparser
import httpx
from fastmcp import Context, FastMCP
from fastmcp.exceptions import ValidationError
from fastmcp.server.middleware import Middleware
from fastmcp.tools import ToolResult
from mcp_types import ToolAnnotations
from prefab_ui.app import PrefabApp
from prefab_ui.components import (Badge, Card, CardContent, Column, DataTable, DataTableColumn, Grid, Heading,
                                  Link, Metric, Muted, Text)
from prefab_ui.components.charts import BarChart, ChartSeries

from common import FOLDER, SOURCES, ConnectionProblem, clean, normalize_url, retry, to_json

TOOL_TIMEOUT_SECONDS = 15
DIGEST_FOLDER = FOLDER / "digests"
READ_ONLY = False  # True after starting with --read-only


@dataclass
class Item:
    """One news item, as a tool returned it and as it is saved in the daily file."""
    title: str
    url: str = ""
    sources: list = field(default_factory=list)
    summary: str = ""
    top_pick: bool = False
    notes: list = field(default_factory=list)  # lines you added by hand in the daily file


# Every item the tools returned, by normalized link. Links that are not in here were made up
# by the LLM. The agent starts a new server for each run, so each run starts empty.
known_items = {}
declined = set()    # (file, link) of deletes the user said no to, so they are asked only once
source_status = {}  # source name -> what happened, for the agent's run report


# ============================================================
# Errors - What can go wrong
#
# "kind" goes to the agent with the message, so it knows whose fault it was.
# ============================================================
class BadCall(Exception):
    """The LLM used a tool wrongly. The message tells it how to fix the call."""
    kind = "bad_call"


class NotFound(Exception):
    """The call was fine, but the file or item isn't there. The message says where to look."""
    kind = "not_found"


class Refused(Exception):
    """The change is not allowed: a read-only caller, or the user declined."""
    kind = "refused"


class SourceError(ConnectionProblem):
    """A website could not be read. The LLM is told to use another one."""
    kind = "source"


def explain(error: Exception, name: str, schema: dict | None) -> tuple[str, str]:
    """Turn any error into its kind and a message that tells the LLM what to do next."""
    cause = error.__cause__ or error  # FastMCP wraps the errors that tools raise
    if isinstance(error, ValidationError):
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))!r}: {e['msg']}" for e in cause.errors()) \
            if hasattr(cause, "errors") else str(error)
        return "bad_call", f"Bad arguments for {name}. {problems}. Fix them to fit this schema: {to_json(schema)}"
    if isinstance(cause, SourceError):
        return cause.kind, f"{cause}. Use another source or tool."
    if isinstance(cause, (BadCall, NotFound, Refused)):
        return cause.kind, str(cause)
    # Anything unexpected, such as a website changing its data format
    return "failed", f"{name} failed: {type(cause).__name__}: {cause}. Try a different tool."


class Guard(Middleware):
    """Stands in front of every tool call: checks the permission, and explains every error."""

    async def on_call_tool(self, context, call_next):
        """Refuse changes for a read-only caller, then run the tool. Never crashes."""
        name = context.message.name
        tool = await context.fastmcp_context.fastmcp.get_tool(name)
        try:
            if tool is None:
                names = [t.name for t in await context.fastmcp_context.fastmcp.list_tools()]
                raise BadCall(f"Unknown tool {name!r}. Available: {', '.join(names)}")
            # A tool counts as changing data unless it is marked as read-only
            if READ_ONLY and not (tool.annotations and tool.annotations.read_only_hint):
                raise Refused(f"{name} was refused: this caller is read-only, so nothing was changed. "
                              "Don't try to change data again. Use the reading tools, and tell the user "
                              "to start the agent without --read-only if they want changes.")
            result = await call_next(context)
        except Exception as e:
            kind, message = explain(e, name, tool.parameters if tool else None)
            result = ToolResult(to_json({"error": message}), is_error=True, meta={"kind": kind})
        result.meta = {**(result.meta or {}), "sources": dict(source_status)}
        return result


mcp = FastMCP("Daily Tech Read", middleware=[Guard()], strict_input_validation=True)


def tool(read_only: bool, **options):
    """Decorator: make a function an MCP tool. read_only=False marks a tool that changes data.

    The docstring is sent to the LLM as the tool's description, so it is written for the LLM.
    """
    def register(func):
        """Give the function to FastMCP, and return it unchanged."""
        description = inspect.getdoc(func).replace("<SOURCE_IDS>", ", ".join(SOURCES))
        mcp.tool(func, description=description, output_schema=None,
                 annotations=ToolAnnotations(read_only_hint=read_only), **options)
        return func
    return register


# ============================================================
# Helpers for the internet tools
# ============================================================
def remember(title: str, url: str, source: str, summary: str):
    """Store an item a tool returned, so its link counts as real from now on.

    If two tools return the same link, the first item stays and gets both sources.
    """
    item = known_items.setdefault(
        normalize_url(url), Item(title=title.lstrip("⭐ "), url=url, summary=summary))
    if source not in item.sources:
        item.sources.append(source)
    source_status[source] = "worked"


def source_failed(name: str, problem: str, retry: bool = False) -> SourceError:
    """Note the failure for the run report, and build the error.

    Returns the error instead of raising it, so callers write `raise source_failed(...)`.
    """
    if source_status.get(name) != "worked":  # it may have worked earlier in this run
        source_status[name] = f"FAILED: {problem}"
    return SourceError(f"{name}: {problem}", retry=retry)


def check_int(name: str, value, low: int, high: int):
    """Raise BadCall unless value is a whole number from low to high.

    type() is used and not isinstance(), because Python counts True as an int.
    """
    if type(value) is not int or not low <= value <= high:
        raise BadCall(f"{name} must be an integer from {low} to {high}. Got {value!r}.")


@retry
async def fetch(name: str, url: str, params: dict | None = None) -> httpx.Response:
    """Download one page, or raise SourceError.

    name is the source's name, used in messages and in the run report.
    Timeouts, network errors and server errors (5xx) are retried. A rate limit or
    another refusal (4xx) is not, because asking again won't help.
    """
    try:
        async with httpx.AsyncClient(follow_redirects=True, headers={"User-Agent": "news-reader/1.0"}) as http:
            response = await asyncio.wait_for(http.get(url, params=params), TOOL_TIMEOUT_SECONDS)
    except TimeoutError:
        raise source_failed(name, "timed out", retry=True)
    except httpx.RequestError as e:
        raise source_failed(name, f"network error ({type(e).__name__})", retry=True)

    status = response.status_code
    if response.is_success:
        if source_status.get(name) != "worked":
            source_status[name] = "answered, but gave no items"
        return response
    if status == 429 or (status == 403 and "rate limit" in response.text.lower()):
        raise source_failed(name, "rate limit hit")
    if status >= 500:
        raise source_failed(name, f"server error {status}", retry=True)
    raise source_failed(name, f"refused the request (HTTP {status})")


async def fetch_json(name: str, url: str, params: dict):
    """Download a page with fetch() and read it as JSON. Raises SourceError if it isn't JSON."""
    response = await fetch(name, url, params)
    try:
        return response.json()
    except ValueError:
        raise source_failed(name, "did not return JSON")


# ============================================================
# Internet tools
#
# A tool that ran but found nothing returns {"error": "...what to try next"}.
# A tool that could not run raises one of the errors above.
# ============================================================
def read_feed(source: dict, content: bytes, limit: int) -> list:
    """Return the newest posts in one downloaded feed, newest first.

    Raises SourceError if the feed has no post with both a title and a link.
    """
    posts = []
    for entry in feedparser.parse(content).entries:
        # Some podcast episodes have no page link, or only link to the show's homepage.
        # Use the audio file then, so that two episodes never share one link.
        audio = entry.enclosures[0].get("href") if entry.get("enclosures") else None
        url = entry.get("link") or ""
        if audio and not re.search(r"[/?]", normalize_url(url)):
            url = audio
        title = clean(entry.get("title"))
        if title and url.startswith("http"):
            when = entry.get("published_parsed") or entry.get("updated_parsed")
            posts.append({
                "title": title,
                "date": time.strftime("%Y-%m-%d %H:%M", when) if when else "",
                "summary": clean(entry.get("summary")),
                "url": url,
                "source": source["name"],
            })
    if not posts:
        raise source_failed(source["name"], "returned no readable posts")
    posts.sort(key=lambda post: post["date"], reverse=True)
    return posts[:limit]


@tool(read_only=True)
async def get_feed_posts(sources: list, limit: int = 3) -> str:
    """Get the newest posts from up to 5 blogs, newsletters, lab blogs or podcasts. Read-only.

    Use it for expert analysis and official announcements.
    sources: 1 to 5 ids from this list: <SOURCE_IDS>
    limit: posts per source, whole number from 1 to 5
    Returns: {"posts": [{title, date, summary, url, source}], "errors": [sources that failed]}
    Example: get_feed_posts(["simon_willison", "zvi", "openai"], 3)
    """
    if not isinstance(sources, list) or not 1 <= len(sources) <= 5:
        raise BadCall(f'sources must be a list of 1 to 5 ids, like ["simon_willison", "zvi"]. Got {sources!r}.')
    # Check everything before downloading anything
    for source_id in sources:
        if not isinstance(source_id, str) or source_id not in SOURCES:
            raise BadCall(f"Unknown source {source_id!r}. Use one of: {', '.join(SOURCES)}.")
    check_int("limit", limit, 1, 5)

    # dict.fromkeys drops repeated ids and keeps the order
    chosen = [SOURCES[source_id] for source_id in dict.fromkeys(sources)]
    # return_exceptions=True: a failed download comes back as an error in the list
    downloads = await asyncio.gather(
        *(fetch(source["name"], source["url"]) for source in chosen), return_exceptions=True)

    posts, problems = [], []
    for source, download in zip(chosen, downloads):
        try:
            if isinstance(download, Exception):
                raise download
            posts += read_feed(source, download.content, limit)
        except Exception as e:  # one failed feed must not lose the others
            problems.append(str(e))
    if not posts:
        raise SourceError("; ".join(problems))

    for post in posts:
        remember(post["title"], post["url"], post["source"], post["summary"])
    return to_json({"posts": posts, "errors": problems})


@tool(read_only=True)
async def search_hn_stories(keyword: str, hours: int) -> str:
    """Search recent Hacker News stories. Read-only.

    Use it to see what developers are discussing.
    keyword: one or two words
    hours: how far back to look, whole number from 1 to 168 (168 = one week)
    Returns: [{title, points, comments, url}]
    Example: search_hn_stories("agent", 168)
    """
    if not isinstance(keyword, str) or not keyword.strip():
        raise BadCall(f'keyword must be one or two words, like "agent". Got {keyword!r}.')
    check_int("hours", hours, 1, 168)

    data = await fetch_json("Hacker News", "https://hn.algolia.com/api/v1/search", {
        "query": keyword,
        "tags": "story",
        "numericFilters": f"created_at_i>{int(time.time()) - hours * 3600}",
        "hitsPerPage": 10,
    })
    stories = []
    for hit in data["hits"]:
        story = {
            "title": clean(hit.get("title")),
            "points": hit.get("points") or 0,
            "comments": hit.get("num_comments") or 0,
            # Ask HN posts have no outside link
            "url": hit.get("url") or f"https://news.ycombinator.com/item?id={hit['objectID']}",
        }
        if story["title"]:
            stories.append(story)
            remember(story["title"], story["url"], "Hacker News",
                     f"{story['points']} points, {story['comments']} comments")
    if not stories:
        return to_json({"error": f"No HN stories for {keyword!r} in the last {hours}h. "
                                 "Try hours=168 or a broader keyword, like 'RAG' instead of 'agentic RAG'."})
    return to_json(stories)


@tool(read_only=True)
async def get_hf_trending_papers(limit: int = 5) -> str:
    """Get today's popular AI research papers from Hugging Face. Read-only.

    Use it for new research. It can't search, so pick the papers that fit the question.
    limit: how many papers, whole number from 1 to 20
    Returns: [{title, upvotes, summary, url}]
    Example: get_hf_trending_papers(10)
    """
    check_int("limit", limit, 1, 20)

    # Get more than needed, then keep the most upvoted ones
    data = await fetch_json("Hugging Face Papers", "https://huggingface.co/api/daily_papers", {"limit": 50})
    papers = [{
        "title": clean(entry["paper"]["title"]),
        "upvotes": entry["paper"].get("upvotes") or 0,
        "summary": clean(entry["paper"].get("summary")),
        "url": f"https://huggingface.co/papers/{entry['paper']['id']}",
    } for entry in data]
    if not papers:
        return to_json({"error": "Hugging Face lists no papers right now. Try search_hn_stories('paper', 168)."})

    papers = sorted(papers, key=lambda paper: paper["upvotes"], reverse=True)[:limit]
    for paper in papers:
        remember(paper["title"], paper["url"], "Hugging Face Papers", paper["summary"])
    return to_json(papers)


@tool(read_only=True)
async def get_new_github_repos(topic: str, days: int) -> str:
    """Find the most-starred GitHub repos created recently. Read-only.

    Use it for new tools and projects.
    topic: one GitHub topic in lowercase, such as "ai-agents" or "llm"
    days: how far back to look, whole number from 1 to 30
    Returns: [{name, stars, description, url}]
    Example: get_new_github_repos("ai-agents", 7)
    """
    if not isinstance(topic, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", topic):
        raise BadCall(f'topic must be lowercase words joined by "-", like "ai-agents" or "llm". Got {topic!r}.')
    check_int("days", days, 1, 30)

    data = await fetch_json("GitHub", "https://api.github.com/search/repositories", {
        "q": f"topic:{topic} created:>={date.today() - timedelta(days=days)}",
        "sort": "stars",
        "per_page": 10,
    })
    repos = [{
        "name": repo["full_name"],
        "stars": repo["stargazers_count"],
        "description": clean(repo["description"]),
        "url": repo["html_url"],
    } for repo in data["items"]]
    if not repos:
        return to_json({"error": f"No new GitHub repos for topic {topic!r} in the last {days} days. "
                                 "Try days=30 or a broader topic like 'llm'."})
    for repo in repos:
        remember(repo["name"], repo["url"], "GitHub", repo["description"])
    return to_json(repos)


# ============================================================
# Daily file - one Markdown file per day, without duplicates
# ============================================================
def merge_items(items: list) -> list:
    """Return the items without duplicates (same link or same title).

    The first one stays and takes over the other's sources and top pick.
    """
    merged = []
    for item in items:
        for kept in merged:
            same_link = item.url and normalize_url(item.url) == normalize_url(kept.url)
            same_title = " ".join(item.title.lower().split()) == " ".join(kept.title.lower().split())
            if same_link or same_title:
                kept.sources += [s for s in item.sources if s not in kept.sources]
                kept.top_pick = kept.top_pick or item.top_pick
                break
        else:  # the loop found no duplicate
            merged.append(item)
    return merged


def read_items(path: Path) -> list:
    """Read the items back from a results file, the reverse of write_items.

    Returns an empty list if the file doesn't exist yet.
    """
    items = []
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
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
            items[-1].notes.append(line)  # keep lines you added by hand
    return items


def write_items(path: Path, items: list):
    """Write all items to the results file as Markdown, one block per item."""
    lines = [f"# Daily Tech Read: {path.stem}", ""]
    for item in items:
        lines += [
            f"## {'⭐ ' if item.top_pick else ''}{item.title}",
            f"- Link: {item.url}",
            f"- Sources: {', '.join(item.sources)}",
            f"- Summary: {item.summary}",
            *item.notes,
            "",
        ]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def day_file(day: str) -> Path:
    """Return the file of a day, "" meaning today. Only a date is accepted, so no other file can be reached."""
    try:
        return DIGEST_FOLDER / f"{date.fromisoformat(day) if day else date.today()}.md"
    except ValueError:
        raise BadCall(f'day must be a date like "{date.today()}", or "" for today. Got {day!r}.')


def load_day(day: str) -> tuple[Path, list]:
    """Return a day's file and its items. Raises NotFound if nothing is saved for that day."""
    path = day_file(day)
    items = read_items(path)
    if not items:
        days = sorted(p.stem for p in DIGEST_FOLDER.glob("*.md"))[-5:]
        raise NotFound(f"Nothing is saved for {path.stem}. "
                       + (f"Use one of the last saved days: {', '.join(days)}." if days
                          else "No day is saved yet. Search for news and use save_to_daily_file first."))
    return path, items


def find_item(items: list, url: str, day: str) -> Item:
    """Return the item with this link, or raise NotFound."""
    for item in items:
        if item.url and normalize_url(item.url) == normalize_url(url):
            return item
    raise NotFound(f"No item with that link on {day}. Nothing was changed. "
                   "Call read_daily_file to see the saved links, then try again.")


# ============================================================
# File tools - create, read, update and delete
# ============================================================
@tool(read_only=False)
async def save_to_daily_file(items: list) -> str:
    """Save the chosen items to today's results file.

    Use it once, after searching and before the final answer. It merges with items
    already saved today and skips duplicates.
    items: list of {"url": a link copied exactly from a tool result, "top_pick": true or false}
    Titles, sources and summaries are filled in for you.
    Returns: {file, added, duplicates, total}
    Example: save_to_daily_file([{"url": "https://example.com/post", "top_pick": true}])
    """
    if not isinstance(items, list) or not items:
        raise BadCall('items must be a list with at least 1 item, like [{"url": "https://...", "top_pick": true}].')
    # Check every item first, so a bad one means nothing is saved
    chosen = []
    for number, item in enumerate(items, 1):
        if not isinstance(item, dict) or not isinstance(item.get("url"), str):
            raise BadCall(f"Item {number} has no url. Every item needs a url and top_pick.")
        if not isinstance(item.get("top_pick"), bool):
            raise BadCall(f"Item {number} needs top_pick set to true or false.")
        known = known_items.get(normalize_url(item["url"]))
        if known is None:
            raise BadCall(f"Item {number} url was not returned by any tool: {item['url']} "
                          "Use only links from tool results.")
        # A copy, with the text from the tool and only top_pick from the LLM
        chosen.append(replace(known, sources=list(known.sources), top_pick=item["top_pick"]))

    # Merge with what is already saved today, then rewrite the file
    path = DIGEST_FOLDER / f"{date.today()}.md"
    saved_before = merge_items(read_items(path))
    merged = merge_items(saved_before + chosen)
    write_items(path, merged)
    added = len(merged) - len(saved_before)
    return to_json({"file": f"{DIGEST_FOLDER.name}/{path.name}", "added": added,
                    "duplicates": len(chosen) - added, "total": len(merged)})


@tool(read_only=True)
async def read_daily_file(day: str = "") -> str:
    """Read the items saved on one day. Read-only.

    Use it to see what is saved, or to get the link of an item to update or delete.
    day: a date like "2026-01-31", or "" for today
    Returns: {day, items: [{title, url, sources, summary, top_pick, notes}]}
    Example: read_daily_file("")
    """
    path, items = load_day(day)
    return to_json({"day": path.stem, "items": [vars(item) for item in items]})


@tool(read_only=False)
async def update_daily_item(url: str, top_pick: bool | None = None, note: str = "", day: str = "") -> str:
    """Change one saved item: mark or unmark it as a top pick, add a note, or both.

    url: the item's link, copied exactly from read_daily_file or a search result
    top_pick: true or false, leave it out to keep it as it is
    note: a short note to add, leave it out for none
    day: a date like "2026-01-31", or "" for today
    Returns: {updated, top_pick, notes}
    Example: update_daily_item("https://example.com/post", true, "Read this first")
    """
    note = clean(note, 300)  # one line, so a note can't look like another item in the file
    if top_pick is None and not note:
        raise BadCall("Nothing to change. Give top_pick, note, or both.")
    path, items = load_day(day)
    item = find_item(items, url, path.stem)
    if top_pick is not None:
        item.top_pick = top_pick
    if note and f"- Note: {note}" not in item.notes:
        item.notes.append(f"- Note: {note}")
    write_items(path, items)
    return to_json({"updated": item.title, "top_pick": item.top_pick, "notes": item.notes})


async def ask_approval(ctx: Context, question: str):
    """Ask the user a yes/no question through the client. Anything but a clear yes raises Refused."""
    try:
        reply = await ctx.elicit(question, response_type=bool)
    except Exception as e:
        raise Refused(f"The user could not be asked for approval ({type(e).__name__}), so nothing was changed. "
                      "Don't try again. Tell the user it was not done.")
    if reply.action != "accept" or reply.data is not True:
        raise Refused("The user did not approve this, so nothing was changed. "
                      "Don't ask again. Continue with the rest, and tell the user it was not done.")


@tool(read_only=False)
async def delete_daily_item(url: str, ctx: Context, day: str = "") -> str:
    """Delete one saved item. The user is asked for approval first, so just call it.

    url: the item's link, copied exactly from read_daily_file or a search result
    day: a date like "2026-01-31", or "" for today
    Returns: {deleted, left}
    Example: delete_daily_item("https://example.com/post")
    """
    path, items = load_day(day)
    item = find_item(items, url, path.stem)
    this_delete = (path, normalize_url(url))
    if this_delete in declined:
        raise Refused("The user already said no to deleting this, so nothing was changed. "
                      "Don't ask again. Continue with the rest, and tell the user it was not done.")
    notes = f" Its {len(item.notes)} line(s) of notes are deleted too." if item.notes else ""
    try:
        await ask_approval(ctx, f'Delete "{item.title}" ({item.url}) from {path.stem}?{notes}')
    except Refused:
        declined.add(this_delete)
        raise
    # Read the file again, because it may have changed while the user was deciding
    items = read_items(path)
    items.remove(find_item(items, url, path.stem))
    write_items(path, items)
    return to_json({"deleted": item.title, "left": len(items)})


# ============================================================
# UI tool - the dashboard, made with Prefab
# ============================================================
def plain(text: str) -> str:
    """Make text from websites safe to show. Prefab would run anything inside {{ }} as an expression."""
    return re.sub(r"([{}])(?=[{}])", r"\1 ", text)


def build_dashboard(day: str, items: list) -> PrefabApp:
    """Lay out one day's items: totals, top picks, a chart and a table."""
    per_source = Counter(source for item in items for source in item.sources)
    top_picks = [item for item in items if item.top_pick]
    with PrefabApp(title=f"Daily Tech Read {day}") as app:
        with Column(gap=6, css_class="max-w-5xl mx-auto p-6"):
            Heading(f"Daily Tech Read: {day}")
            with Grid(columns=3, gap=4):
                for label, value in (("Items saved", len(items)), ("Top picks", len(top_picks)),
                                     ("Sources", len(per_source))):
                    with Card(), CardContent():
                        Metric(label=label, value=value)
            if top_picks:
                Heading("Top picks", level=2)
                with Grid(columns=2, gap=4):
                    for item in top_picks:
                        with Card(), CardContent(), Column(gap=2):
                            if item.url.startswith(("https://", "http://")):
                                Link(plain(item.title), href=plain(item.url), target="_blank")
                            else:
                                Text(plain(item.title))
                            Muted(plain(item.summary))
                            for note in item.notes:
                                Text(plain(note.removeprefix("- ")))
                            Badge(plain(", ".join(item.sources)), variant="secondary")
            Heading("Items per source", level=2)
            BarChart(data=[{"source": f"{plain(name)} ({count})", "items": count} for name, count in per_source.most_common()],
                     series=[ChartSeries(data_key="items", label="Items")], x_axis="source", height=220,
                     show_y_axis=False, show_legend=False)
            Heading("All items", level=2)
            DataTable(
                columns=[DataTableColumn(key="title", header="Title", sortable=True, cell_class="whitespace-normal"),
                         DataTableColumn(key="sources", header="Sources", sortable=True),
                         DataTableColumn(key="summary", header="Summary", cell_class="whitespace-normal")],
                rows=[{"title": ("⭐ " if item.top_pick else "") + plain(item.title),
                       "sources": plain(", ".join(item.sources)),
                       "summary": plain(item.summary)} for item in items],
                search=True)
    return app


@tool(read_only=True, app=True)
async def show_dashboard(day: str = "") -> ToolResult:
    """Show the user one day's saved items on a dashboard in their browser. Read-only.

    Use it after all changes are done, and whenever the user asks to see or show something.
    day: a date like "2026-01-31", or "" for today
    Returns: a confirmation. The user sees the page, you don't.
    Example: show_dashboard("")
    """
    path, items = load_day(day)
    return ToolResult(to_json({"shown": f"dashboard for {path.stem}", "items": len(items)}),
                      structured_content=build_dashboard(path.stem, items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="The Daily Tech Read MCP server.")
    parser.add_argument("--read-only", action="store_true", help="refuse every tool that changes data")
    # A mistyped option stops the server here, instead of starting it with full access
    READ_ONLY = parser.parse_args().read_only
    # The agent reads stdout, so nothing else may be printed there
    mcp.run(show_banner=False, log_level="CRITICAL")
