"""Shows Prefab pages in a browser tab: the dashboard, and the card that asks for approval.

A small web server runs on this computer only, while the agent runs. Every page gets a
random address, so other websites open in the browser can't press Approve for you.
"""
import asyncio
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from prefab_ui.actions import Fetch, SetState, ShowToast
from prefab_ui.app import PrefabApp
from prefab_ui.components import Button, Card, CardContent, Column, Heading, Muted, Row, Text
from prefab_ui.components.control_flow import Else, If
from prefab_ui.rx import STATE

APPROVAL_SECONDS = 120  # no answer by then means no
DATA_START = '<script id="prefab:initial-data" type="application/json">'
PAGE_SECONDS = 20       # how long the browser may take to load a page

pages = {}      # address -> HTML
loaded = set()  # addresses the browser has loaded
waiting = set() # addresses of cards that still wait for a click
answers = {}    # address -> True for Approve, False for Decline
server = None


class Handler(BaseHTTPRequestHandler):
    """Sends the pages, and receives the click on an approval card."""

    def reply(self, status: int, content_type: str, body: bytes):
        """Send one response."""
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        """Send a page, if the address is one of ours."""
        if self.path not in pages:
            return self.reply(404, "text/plain", b"This page is not available.")
        self.reply(200, "text/html; charset=utf-8", pages[self.path].encode("utf-8"))
        loaded.add(self.path)

    def do_POST(self):
        """Note Approve or Decline. Anything but a clear approve counts as decline."""
        if self.path not in waiting:
            return self.reply(410, "text/plain", b"The agent is no longer waiting.")
        waiting.discard(self.path)
        try:
            approved = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["approve"] is True
        except (ValueError, KeyError, TypeError):
            approved = False
        answers[self.path] = approved
        self.reply(200, "application/json", b"{}")

    def log_message(self, *args):
        """Keep the console for the agent's own steps."""


async def wait_until(done, seconds: float) -> bool:
    """Wait until done() is true. Returns False if that takes longer than `seconds`."""
    end = time.monotonic() + seconds
    while not done():
        if time.monotonic() > end:
            return False
        await asyncio.sleep(0.1)
    return True


def add_page(app: PrefabApp, address: str) -> str:
    """Put a page on the web server, starting it if needed. Returns the full link."""
    global server
    if server is None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)  # port 0: any free port
        threading.Thread(target=server.serve_forever, daemon=True).start()
    # "bundled" puts everything Prefab needs into the page, so it also works offline
    page = app.html(renderer_mode="bundled")
    # The page's data is the JSON in its last <script>. A title with "<!--<script>" in it would
    # confuse the browser and leave the page empty, so write every "<" in the JSON as \u003c.
    start = page.rindex(DATA_START) + len(DATA_START)
    end = page.index("</script>", start)
    pages[address] = page[:start] + page[start:end].replace("<", "\\u003c") + page[end:]
    return f"http://127.0.0.1:{server.server_port}{address}"


async def show_page(ui: dict) -> bool:
    """Open the page an MCP tool returned, and wait until the browser has it. Returns False if it doesn't.

    Without the wait, the agent could end before the browser loads the page.
    """
    address = f"/{secrets.token_urlsafe(16)}"
    link = add_page(PrefabApp.from_json(ui), address)
    print(f"  [dashboard: {link}]")
    await asyncio.to_thread(webbrowser.open, link)
    return await wait_until(lambda: address in loaded, PAGE_SECONDS)


def approval_card(question: str, address: str) -> PrefabApp:
    """The page with the question and the two buttons."""
    def click(approve: bool, text: str) -> Fetch:
        """Send the answer, then replace the buttons with a short confirmation."""
        return Fetch.post(address, body={"approve": approve}, on_success=SetState("answer", text),
                          on_error=ShowToast("The agent is no longer waiting. Nothing was changed.", variant="error"))

    # The question is kept in the state, so Prefab shows it as text and never as an expression
    with PrefabApp(title="Approval needed", state={"question": question, "answer": ""}) as app:
        with Column(css_class="max-w-xl mx-auto p-6"), Card(), CardContent(), Column(gap=4):
            Heading("Approval needed", level=2)
            Text(STATE.question)
            with If(STATE.answer):
                Muted(STATE.answer)
            with Else(), Row(gap=2):
                Button("Approve", variant="destructive", on_click=click(True, "Approved. You can close this tab."))
                Button("Decline", variant="outline", on_click=click(False, "Declined. You can close this tab."))
    return app


async def ask(question: str) -> bool:
    """Ask the user in a browser tab. True only if they click Approve in time."""
    address = f"/{secrets.token_urlsafe(16)}"
    waiting.add(address)
    link = add_page(approval_card(question, address), address)
    print(f"  [approval needed: {question}\n   answer within {APPROVAL_SECONDS}s at {link}]")
    await asyncio.to_thread(webbrowser.open, link)
    await wait_until(lambda: address in answers, APPROVAL_SECONDS)
    waiting.discard(address)
    approved = answers.get(address, False)
    print(f"  [{'approved' if approved else 'declined' if address in answers else 'no answer, so declined'}]")
    return approved
