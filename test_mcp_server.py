"""Contract tests for the MCP server: what any client can rely on. No LLM, key or network needed.

Every test calls the server through a real MCP client.

Run:  python -m unittest test_mcp_server
"""
import json
import logging
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from fastmcp import Client
from fastmcp.client.elicitation import ElicitResult

import database
import mcp_server

STORY = "https://example.com/story"


class ContractTests(unittest.IsolatedAsyncioTestCase):
    """Tools, permissions and errors, on a temporary database with one saved item."""

    async def asyncSetUp(self):
        logging.getLogger("fastmcp").setLevel(logging.CRITICAL)  # expected errors stay quiet
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (patch.object(database, "DB_FILE", Path(folder.name) / "test.db"),
                        patch.object(database, "OLD_DIGESTS", Path(folder.name) / "digests")):
            patcher.start()
            self.addCleanup(patcher.stop)
        mcp_server.known_items.clear()
        mcp_server.declined.clear()
        mcp_server.remember("A story", STORY, "Hacker News", "5 points")
        self.approve = True
        self.questions = []
        await self.call("save_items", items=[{"url": STORY, "top_pick": False}])
        self.before = self.rows()

    def rows(self):
        """Return everything in the table."""
        with database.open_db() as db:
            return [tuple(row) for row in db.execute("SELECT * FROM items")]

    async def answer(self, message, response_type, params, context):
        """Plays the user: approve or decline."""
        self.questions.append(message)
        return ElicitResult(action="accept", content={"value": True}) if self.approve \
            else ElicitResult(action="decline")

    async def call(self, name, can_ask=True, **args):
        """Call a tool through MCP. Returns the whole result."""
        handler = {"elicitation_handler": self.answer} if can_ask else {}
        async with Client(mcp_server.mcp, mode="legacy", **handler) as client:
            self.result = await client.call_tool(name, args, raise_on_error=False)
        return json.loads(self.result.content[0].text)

    async def error(self, name, **args):
        """Call a tool that must fail and must not change the database. Returns its message."""
        message = (await self.call(name, **args))["error"]
        self.assertTrue(self.result.is_error)
        self.assertEqual(self.rows(), self.before)
        return message

    async def test_tools_are_described(self):
        async with Client(mcp_server.mcp) as client:
            tools = {tool.name: tool for tool in await client.list_tools()}
        self.assertEqual(set(tools), {
            "get_feed_posts", "search_hn_stories", "get_hf_trending_papers", "get_new_github_repos",
            "save_items", "read_items", "update_item", "delete_item", "show_dashboard"})
        for name, tool in tools.items():
            self.assertIn(f"Example: {name}(", tool.description)
            for argument in tool.input_schema["properties"]:
                self.assertIn(f"{argument}:", tool.description)
        self.assertEqual({name for name, tool in tools.items() if not tool.annotations.read_only_hint},
                         {"save_items", "update_item", "delete_item"})

    async def test_create_read_update_delete(self):
        self.assertEqual((await self.call("read_items"))["items"][0]["url"], STORY)
        await self.call("update_item", url=STORY, top_pick=True, note="Read\nfirst'); DROP TABLE items;--")
        item, = (await self.call("read_items"))["items"]  # the note is only text, never SQL
        self.assertEqual((item["top_pick"], item["notes"]), (True, ["Read first'); DROP TABLE items;--"]))
        self.assertEqual(await self.call("delete_item", url=STORY), 
                         {"deleted": "A story", "day": str(date.today())})
        self.assertIn(STORY, self.questions[0])
        self.assertIn("1 note(s)", self.questions[0])
        self.assertIn("Nothing is saved", (await self.call("read_items"))["error"])

    async def test_read_only_caller_can_read_but_not_change(self):
        with patch.object(mcp_server, "READ_ONLY", True):
            for name, args in (("save_items", {"items": [{"url": STORY, "top_pick": True}]}),
                               ("update_item", {"url": STORY, "top_pick": True}),
                               ("delete_item", {"url": STORY})):
                self.assertIn("read-only", await self.error(name, **args))
            self.assertEqual(self.questions, [])
            self.assertEqual(len((await self.call("read_items"))["items"]), 1)

    async def test_mistyped_option_does_not_give_full_access(self):
        server = subprocess.run([sys.executable, mcp_server.__file__, "--readonly"], stdin=subprocess.DEVNULL,
                                capture_output=True, text=True, timeout=30)
        self.assertNotEqual(server.returncode, 0)
        self.assertIn("unrecognized arguments", server.stderr)

    async def test_delete_needs_approval(self):
        self.approve = False
        self.assertIn("did not approve", await self.error("delete_item", url=STORY))
        self.assertIn("already said no", await self.error("delete_item", url=STORY))
        self.assertEqual(len(self.questions), 1)
        mcp_server.declined.clear()
        self.assertIn("could not be asked", await self.error("delete_item", url=STORY, can_ask=False))

    async def test_errors_say_what_to_do_next(self):
        for name, args, next_step in (
            ("delete_item", {"url": "https://example.com/nope"}, "Call read_items"),
            ("update_item", {"url": STORY}, "Give top_pick, note, or both"),
            ("read_items", {"day": "2020-01-01"}, f"last saved days: {date.today()}"),
            ("read_items", {"day": "../../etc/passwd"}, "day must be a date like"),
            ("save_items", {"items": [{"url": "https://made.up", "top_pick": True}]}, "only links from tool results"),
            ("search_hn_stories", {"keyword": "x"}, "fit this schema"),
        ):
            self.assertIn(next_step, await self.error(name, **args))

    async def test_dashboard_is_a_prefab_page(self):
        await self.call("update_item", url=STORY, top_pick=True, note="{{ evil }}")
        self.assertEqual((await self.call("show_dashboard"))["items"], 1)
        page = json.dumps(self.result.structured_content)
        self.assertIn("$prefab", self.result.structured_content)
        self.assertIn("A story", page)
        self.assertNotIn("{{ evil }}", page)  # text from outside never runs as a Prefab expression


if __name__ == "__main__":
    unittest.main()
