"""Helpers that both agent.py and mcp_server.py use."""
import asyncio
import functools
import html
import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit

FOLDER = Path(__file__).parent
MAX_RETRIES = 2  # waits 2s, then 4s

# Feed id -> its line in sources.json. Add a feed there, no code change needed.
SOURCES = {s["id"]: s for s in json.loads((FOLDER / "sources.json").read_text(encoding="utf-8"))}


class ConnectionProblem(Exception):
    """Something on the network failed.

    retry: True if trying again may help
    wait: seconds to wait first, or 0 for the normal 2s and then 4s
    """

    def __init__(self, message: str, retry: bool = False, wait: float = 0):
        """Store the message and how to retry."""
        super().__init__(message)
        self.retry = retry
        self.wait = wait


def retry(func):
    """Decorator: run an async function again if it fails with a problem that may pass.

    Tries up to MAX_RETRIES more times and prints every wait. After the last
    try, the error goes on to the caller.
    """
    @functools.wraps(func)  # keep the function's own name and docstring
    async def wrapper(*args, **kwargs):
        """Call the function, and call it again after a wait if needed."""
        for attempt in range(MAX_RETRIES + 1):
            try:
                return await func(*args, **kwargs)
            except ConnectionProblem as e:
                if not e.retry or attempt == MAX_RETRIES:
                    raise
                wait = e.wait or 2 * 2**attempt  # 2s, then 4s
                # To stderr, because the MCP server talks to the agent over stdout
                print(f"  [{e}, retry {attempt + 1} of {MAX_RETRIES} in {wait:.0f}s]", file=sys.stderr)
                await asyncio.sleep(wait)
    return wrapper


def to_json(data) -> str:
    """Turn a tool result into JSON text for the LLM, keeping letters like é readable.

    The encode/decode step replaces broken characters that would crash a later request.
    """
    return json.dumps(data, ensure_ascii=False).encode("utf-8", "replace").decode("utf-8")


def clean(text, limit: int = 200) -> str:
    """Turn text from a website into one short plain line.

    Removes HTML tags, line breaks and extra spaces, then cuts it to `limit`
    characters. Short results matter because they are resent on every LLM call.
    """
    text = re.sub(r"</?[a-zA-Z!][^>]*>", " ", text or "")
    text = " ".join(html.unescape(text).split())
    return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"


def normalize_url(url: str) -> str:
    """Shorten a link so that two links to the same page become equal.

    Ignores http/https, "www.", a trailing slash, "#..." and "utm_..." tracking.
    Example: "https://www.a.com/x/?utm_source=y#top" becomes "a.com/x".
    """
    url = re.sub(r"^(https?://)?(www\.)?", "", url.strip(), flags=re.IGNORECASE)
    try:
        parts = urlsplit("//" + url)
    except ValueError:
        return url
    # Keep real parameters like ?id=123, drop tracking ones
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith("utm_")]
    link = parts.netloc.lower() + parts.path.rstrip("/")
    return f"{link}?{urlencode(query)}" if query else link
