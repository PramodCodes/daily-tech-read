"""Tests with made-up LLM replies and made-up websites. No key or network needed.

Run:  python -m unittest
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import httpx2
from google.genai import errors

import agent

# Made-up website data
STORY = "https://example.com/story"
HN = {"hits": [{"title": "A story", "url": STORY, "points": 5, "num_comments": 2, "objectID": "1"}]}
FEED = b"""<rss version="2.0"><channel><title>x</title>
<item><title>Old</title><link>https://example.com/old</link><pubDate>Mon, 01 Dec 2025 10:00:00 GMT</pubDate></item>
<item><title>New</title><link>https://example.com/new</link><description>&lt;p&gt;Hi &amp;amp; bye&lt;/p&gt;</description>
<pubDate>Tue, 02 Dec 2025 10:00:00 GMT</pubDate></item></channel></rss>"""

# Made-up LLM replies
SEARCH = '{"reason": "r", "tool_name": "search_hn_stories", "tool_arguments": {"keyword": "agent", "hours": 24}}'
SAVE = json.dumps({"reason": "r", "tool_name": "save_to_daily_file",
                   "tool_arguments": {"items": [{"url": STORY, "top_pick": True}]}})
ANSWER = json.dumps({"reason": "r", "answer": f"1. [A story]({STORY})."})


class Base(unittest.IsolatedAsyncioTestCase):
    """Shared setup: fake websites, no real waiting, no printing, and a temporary digests folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.sleep = AsyncMock()
        self.requests = []
        self.site = lambda request: httpx.Response(200, json=HN)
        real_client = httpx.AsyncClient

        def answer_request(request):
            self.requests.append(request)
            return self.site(request)

        for patcher in (
            patch.object(agent, "DIGEST_FOLDER", self.folder / "digests"),
            patch.object(agent.asyncio, "sleep", self.sleep),
            patch.object(agent.httpx, "AsyncClient", lambda **kw: real_client(
                transport=httpx.MockTransport(answer_request), **kw)),
            patch("builtins.print"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        agent.run = agent.RunState()
        agent.last_llm_start = None

    async def run_replies(self, *replies, query="news?"):
        """Run the agent with these LLM replies. Keeps every prompt that was sent."""
        self.llm = AsyncMock(side_effect=replies)
        with patch.object(agent, "call_llm", self.llm):
            answer = await agent.run_agent(query)
        self.prompts = [call.args[1] for call in self.llm.await_args_list]
        return answer


class LoopTests(Base):
    """The agent loop: history, checks on answers, and when it stops."""

    async def test_every_call_carries_the_full_history(self):
        self.assertIn(STORY, await self.run_replies(SEARCH, SAVE, ANSWER))
        for before, after in zip(self.prompts, self.prompts[1:]):
            self.assertTrue(after.startswith(before))
            self.assertGreater(len(after), len(before))

    async def test_answer_needs_a_search_and_a_save(self):
        self.assertIsNotNone(await self.run_replies(ANSWER, SEARCH, ANSWER, SAVE, ANSWER))
        self.assertIn("Search with a tool first", self.prompts[1])
        self.assertIn("Save the items first", self.prompts[3])

    async def test_nothing_found_can_be_answered_without_saving(self):
        self.site = lambda request: httpx.Response(200, json={"hits": []})
        self.assertEqual(await self.run_replies(SEARCH, '{"answer": "Nothing found."}'), "Nothing found.")
        self.assertIn("Try hours=168", self.prompts[1])

    async def test_made_up_result_is_not_kept(self):
        await self.run_replies(SEARCH + '\nTool Result: [{"title": "FAKE"}]', SAVE, ANSWER)
        self.assertNotIn("FAKE", self.prompts[1])

    async def test_unknown_link_is_sent_back_once_then_removed(self):
        fake = '{"answer": "See https://fake.com/x."}'
        answer = await self.run_replies(SEARCH, SAVE, fake, fake)
        self.assertIn("https://fake.com/x", self.prompts[3])
        self.assertEqual(answer, "See [link removed: not from a tool].")

    async def test_stops_after_three_bad_replies(self):
        self.assertIsNone(await self.run_replies("", "hello", "[1]", ANSWER))
        self.assertEqual(self.llm.await_count, 3)

    async def test_repeated_call_is_not_run_again(self):
        await self.run_replies(SEARCH, SEARCH, SAVE, ANSWER)
        self.assertEqual(len(self.requests), 1)
        self.assertIn("already have this result", self.prompts[2])

    async def test_failed_call_may_be_repeated(self):
        self.site = lambda request: httpx.Response(429) if len(self.requests) == 1 else httpx.Response(200, json=HN)
        self.assertIsNotNone(await self.run_replies(SEARCH, SEARCH, SAVE, ANSWER))

    async def test_failing_websites_are_not_counted_as_bad_replies(self):
        self.site = lambda request: httpx.Response(404)
        await self.run_replies(*[SEARCH] * 10)
        self.assertEqual(self.llm.await_count, 10)

    async def test_skipped_source_is_sent_back_once(self):
        self.site = lambda request: (httpx.Response(200, json=HN) if "algolia" in request.url.host
                                     else httpx.Response(404))
        feeds = '{"tool_name": "get_feed_posts", "tool_arguments": {"sources": ["zvi"]}}'
        # The feed fails, but it was tried, so saving is allowed afterwards
        self.assertIsNotNone(await self.run_replies(SEARCH, SAVE, feeds, SAVE, ANSWER, query="HN and Blogs?"))
        self.assertIn("Call get_feed_posts first", self.prompts[2])
        # An LLM that insists is not blocked, and a question without source words is never sent back
        self.assertIsNotNone(await self.run_replies(SEARCH, SAVE, SAVE, ANSWER, query="HN, no blogs"))
        self.assertIsNotNone(await self.run_replies(SEARCH, SAVE, ANSWER, query="what's new?"))

    async def test_feeds_named_in_the_question(self):
        self.assertEqual(agent.named_feeds("Check OpenAI, Google DeepMind, Simon Willison, Zvi and Ben’s Bites"),
                         ["simon_willison", "zvi", "bens_bites", "openai", "deepmind"])
        self.assertEqual(agent.named_feeds("latest AI news about training data"), [])
        self.site = lambda request: (httpx.Response(200, json=HN) if "algolia" in request.url.host
                                     else httpx.Response(200, content=FEED))
        feeds = '{"tool_name": "get_feed_posts", "tool_arguments": {"sources": ["zvi"]}}'
        rest = feeds.replace("zvi", "openai")
        self.assertIsNotNone(await self.run_replies(SEARCH, feeds, SAVE, rest, SAVE, ANSWER, query="HN, Zvi, OpenAI"))
        self.assertIn("get_feed_posts for openai (at most 5 per call)", self.prompts[3])

    async def test_report(self):
        def site(request):
            if "algolia" in request.url.host:
                return httpx.Response(200, json=HN)
            return httpx.Response(200, content=FEED) if "substack" in request.url.host else httpx.Response(404)
        self.site = site
        feeds = '{"tool_name": "get_feed_posts", "tool_arguments": {"sources": ["zvi", "openai"]}}'
        fake = '{"answer": "https://fake.com/x"}'
        await self.run_replies("hello", "```json\n" + SEARCH + "\n```", feeds, '{"tool_name": "nope"}', SAVE, fake, ANSWER)
        self.assertEqual(agent.run.source_status["Hacker News"], "worked")
        self.assertEqual(agent.run.source_status["Don't Worry About the Vase"], "worked")
        self.assertIn("FAILED: refused the request (HTTP 404)", agent.run.source_status["OpenAI News"])
        self.assertEqual(agent.run.reply_counts,
                         {"good": 4, "bad JSON": 1, "wrong tool call": 1, "refused": 1, "repaired": 1})
        self.assertEqual(agent.run.invented_links, {"https://fake.com/x"})

    async def test_wrong_reply_shapes(self):
        both = '{"tool_name": "search_hn_stories", "answer": "x"}'
        await self.run_replies('{"foo": 1}', both, '{"answer": ["x"]}')
        self.assertIn("one of these two formats", self.prompts[1])
        self.assertIn("one of these two formats", self.prompts[2].split("Assistant:")[-1])


class ParserTests(unittest.TestCase):
    """Messy LLM text, and finding links in an answer."""

    def test_messy_text(self):
        for text in ('{"answer": "a"}', '```json\n{"answer": "a"}\n```', 'Sure! {"answer": "a"} Bye {',
                     'Use {this}: {"answer": "a"}', '{"answer": "a"}\n{"answer": "b"}',
                     '```json\n{"answer": "a"}\n```\nDone.', '{"answer": "a", "tool_name": null}'):
            self.assertEqual(agent.parse_llm_response(text), {"answer": "a"}, text)
        self.assertEqual(agent.parse_llm_response('{"answer": "a\nb"}'), {"answer": "a\nb"})

    def test_no_object(self):
        for text in ("", "```\n```", "hello", "[1]", '"x"', "{broken"):
            with self.assertRaises(ValueError, msg=text):
                agent.parse_llm_response(text)

    def test_links(self):
        agent.run = agent.RunState()
        agent.remember("t", "https://a.com/x_(y)", "s", "")
        self.assertEqual(agent.unknown_links("([t](http://www.a.com/x_(y)/?utm_source=z)), **https://b.com/**"),
                         ["https://b.com/"])


class ToolTests(Base):
    """Bad tool calls, failing websites and strange data."""

    async def error(self, name, args):
        """Run a tool that should fail, and return its error message."""
        result = await agent.run_tool(name, args)
        self.assertFalse(result.ok)
        return json.loads(result.content)["error"]

    async def test_system_prompt_describes_every_tool(self):
        prompt = agent.build_system_prompt()
        self.assertEqual(len(agent.tools), 5)
        for name, func in agent.tools.items():
            self.assertIn(f"{name}(", prompt)
            self.assertIn("Example: " + name, func.__doc__)
        self.assertIn("simon_willison, zvi", prompt)
        self.assertNotRegex(prompt, "<(TODAY|TOOLS|SOURCE_IDS)>")

    async def test_bad_calls_explain_the_fix(self):
        for name, args, expected in (
            ("nope", {}, "Available: get_feed_posts"),
            (["x"], {}, "Unknown tool"),
            ("search_hn_stories", [], "must be a JSON object"),
            ("search_hn_stories", {"keyword": "x"}, "'hours'"),
            ("search_hn_stories", {"keyword": "x", "hours": 1, "z": 1}, "'z'"),
            ("search_hn_stories", {"keyword": " ", "hours": 1}, "one or two words"),
            ("search_hn_stories", {"keyword": "x", "hours": 999}, "from 1 to 168"),
            ("get_feed_posts", {"sources": "zvi"}, "must be a list"),
            ("get_feed_posts", {"sources": ["anthropic"]}, "Use one of: simon_willison"),
            ("get_feed_posts", {"sources": ["zvi"], "limit": "five"}, "from 1 to 5. Got 'five'"),
            ("get_hf_trending_papers", {"limit": True}, "from 1 to 20"),
            ("get_new_github_repos", {"topic": "AI agents", "days": 7}, "ai-agents"),
            ("save_to_daily_file", {"items": []}, "at least 1"),
            ("save_to_daily_file", {"items": [{"top_pick": True}]}, "Item 1 has no url"),
            ("save_to_daily_file", {"items": [{"url": "https://fake.com", "top_pick": True}]}, "not returned by any"),
        ):
            self.assertIn(expected, await self.error(name, args))
        self.assertEqual(self.requests, [])

    async def test_one_failed_feed_keeps_the_others(self):
        self.site = lambda request: (httpx.Response(200, content=FEED) if "substack" in request.url.host
                                     else httpx.Response(404))
        result = json.loads((await agent.run_tool("get_feed_posts", {"sources": ["zvi", "openai"]})).content)
        self.assertEqual([post["title"] for post in result["posts"]], ["New", "Old"])
        self.assertEqual(result["posts"][0]["summary"], "Hi & bye")
        self.assertIn("OpenAI News: refused", result["errors"][0])

    async def test_episodes_that_link_to_the_homepage_use_their_audio_link(self):
        episode = '<item><title>{0}</title><link>{1}</link><enclosure url="https://audio.com/{0}.mp3"/></item>'
        feed = "<rss version='2.0'><channel>" + episode.format("one", "https://show.com/") + episode.format(
            "two", "") + episode.format("three", "https://show.com/ep3") + "</channel></rss>"
        posts = agent.read_feed({"name": "Show"}, feed.encode(), 5)
        self.assertEqual([post["url"] for post in posts],
                         ["https://audio.com/one.mp3", "https://audio.com/two.mp3", "https://show.com/ep3"])

    async def test_network_error_is_retried_twice(self):
        def fail(request):
            raise httpx.ConnectError("down")
        self.site = fail
        self.assertIn("ConnectError", await self.error("get_hf_trending_papers", {}))
        self.assertEqual(len(self.requests), 3)
        self.assertEqual([call.args[0] for call in self.sleep.await_args_list], [2, 4])

    async def test_unexpected_data_does_not_crash(self):
        self.site = lambda request: httpx.Response(200, json={"surprise": 1})
        self.assertIn("KeyError", await self.error("search_hn_stories", {"keyword": "x", "hours": 1}))


class DailyFileTests(Base):
    """Saving, merging and removing duplicates."""

    async def save(self, *items):
        """Save (url, top_pick) pairs and return the tool's result."""
        return json.loads((await agent.run_tool(
            "save_to_daily_file", {"items": [{"url": u, "top_pick": t} for u, t in items]})).content)

    async def test_second_run_merges_into_one_file(self):
        agent.remember("A story", STORY, "Hacker News", "s")
        agent.remember("Other", "https://example.com/other", "GitHub", "")
        self.assertEqual((await self.save((STORY, False)))["added"], 1)

        agent.run = agent.RunState()  # a new run on the same day
        agent.remember("Renamed", "http://www.example.com/story/?utm_source=x#top", "Techmeme", "s2")
        agent.remember("a  STORY", "https://mirror.com/a", "Zvi", "s3")
        agent.remember("Third", "https://example.com/third", "GitHub", "")
        result = await self.save(("https://example.com/story", True), ("https://mirror.com/a", False),
                                 ("https://example.com/third", False))
        self.assertEqual((result["added"], result["duplicates"], result["total"]), (1, 2, 2))

        files = list((self.folder / "digests").iterdir())
        self.assertEqual(len(files), 1)
        first = agent.read_daily_file(files[0])[0]
        self.assertEqual((first.title, first.url, first.summary, first.top_pick),
                         ("A story", STORY, "s", True))
        self.assertEqual(first.sources, ["Hacker News", "Techmeme", "Zvi"])

    async def test_notes_added_by_hand_are_kept(self):
        agent.remember("A story", STORY, "Hacker News", "s")
        path = self.folder / "digests" / (await self.save((STORY, False)))["file"].split("/")[1]
        path.write_text(path.read_text(encoding="utf-8") + "my note\n", encoding="utf-8")
        await self.save((STORY, False))
        self.assertIn("my note", path.read_text(encoding="utf-8"))


class LLMCallTests(Base):
    """The wait between Gemini calls, retries, and giving up."""

    async def call(self, *results):
        """Run call_llm while Gemini gives these replies or errors, and note the calls and waits."""
        generate = AsyncMock(side_effect=results)
        with patch.object(agent, "client") as client:
            client.aio.models.generate_content = generate
            try:
                return await agent.call_llm("system", "hi")
            finally:
                self.calls = generate.await_count
                self.waits = [call.args[0] for call in self.sleep.await_args_list]

    def reply(self, text):
        """A made-up Gemini reply."""
        return type("Reply", (), {"text": text})()

    async def test_first_call_does_not_wait_and_second_does(self):
        self.assertEqual(await self.call(self.reply(None)), "")
        self.assertEqual(self.waits, [])
        await self.call(self.reply("ok"))
        self.assertAlmostEqual(self.waits[0], agent.LLM_GAP_SECONDS, delta=0.5)

    async def test_retries(self):
        limit = errors.ClientError(429, {"error": {"message": "Please retry in 12.5s."}})
        self.assertEqual(await self.call(limit, self.reply("ok")), "ok")
        self.assertEqual(self.waits[0], 13.5)
        for problem in (errors.ServerError(503, {}), TimeoutError(), httpx2.ConnectError("down")):
            self.assertEqual(await self.call(problem, self.reply("ok")), "ok")

    async def test_gives_up(self):
        with self.assertRaisesRegex(agent.LLMError, "network error"):
            await self.call(*[httpx2.ConnectError("down")] * 3)
        self.assertEqual(self.calls, 3)
        day = errors.ClientError(429, {"error": {"details": [{"quotaId": "RequestsPerDayPerProject-FreeTier"}]}})
        for error, expected in ((day, "midnight Pacific"),
                                (errors.ClientError(400, {"error": {"message": "API key not valid."}}), "not valid")):
            with self.assertRaisesRegex(agent.LLMError, expected):
                await self.call(error)
            self.assertEqual(self.calls, 1)


if __name__ == "__main__":
    unittest.main()
