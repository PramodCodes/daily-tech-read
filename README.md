# daily-tech-read

An AI news agent in plain Python. It calls Gemini in a loop, fetches live news with tools, prints every step, and saves the best items to a SQLite database.

The tools live in an MCP server. It can search the internet, manage the saved items, and show them on a [Prefab](https://prefab.prefect.io/docs/welcome) dashboard in your browser.

| File | What it does |
|---|---|
| `agent.py` | The Gemini loop. Starts the MCP server and calls its tools |
| `mcp_server.py` | Every tool, the permissions and the error messages |
| `database.py` | The SQLite table and everything that reads or changes it |
| `browser.py` | Opens the dashboard and the approval card in a browser tab |
| `build_site.py` | Turns the saved news into web pages |
| `common.py` | Small helpers that the others share |

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\activate`.

Create a `.env` file next to `agent.py`. Git ignores it, so the key stays on your computer.

```
GEMINI_API_KEY=your-key-here
```

To stay on the free tier, create the key in a project without billing in [AI Studio](https://aistudio.google.com/apikey). The model is `gemini-3.5-flash-lite` unless you set `GEMINI_MODEL`.

## Run

```
python agent.py
python agent.py "Any new open-source LLM repos this week?"
python agent.py --read-only "Show me today's dashboard"
```

One question that uses the internet, the database and the dashboard:

```
python agent.py "Find the top 5 AI agent stories this week on Hacker News and GitHub, save them, delete the least useful one, and show me the rest on a dashboard."
```

Results go to the SQLite file `local.db`, which Git ignores. Every story is stored only once: a second run on the same day merges duplicates, and a story saved on an earlier day stays on that day. Set `NEWS_DB=news.db` to use another file, for example in a daily website job that commits it.

If you have Markdown files in `digests/` from before the database, the first run copies their items. The files themselves are not changed.

To look at the data without the agent:

```
python -m sqlite3 local.db "SELECT day, top_pick, title FROM items ORDER BY day DESC, id"
```

Each run ends with a report: which sources worked or failed, how many LLM replies were good or bad, and which invented links were blocked. It can't tell whether the wording of the answer is accurate, so check important items at their link.

To save a console log as well:

```
mkdir -p logs
python agent.py 2>&1 | tee logs/example-1.txt
```

## Daily website

[`daily.yml`](.github/workflows/daily.yml) runs the agent every day around 7:17 AM India time, commits the updated `news.db`, and publishes the site on GitHub Pages. Each run updates the same file, and earlier versions stay in the Git history.

It starts once the file is on the `main` branch. Before that, in the repo's settings:

1. Under **Secrets and variables > Actions**, add a secret named `GEMINI_API_KEY_FT` with your free-tier key.
2. Under **Pages**, set **Source** to **GitHub Actions**.

To start a run yourself, open **Actions > Daily news > Run workflow**. Only this job should change `news.db`, because Git can't merge two versions of it.

To see the site with your own saved news, run `python build_site.py` and open `_site/index.html`.

## Tools

| Kind | Tool | What it does |
|---|---|---|
| Internet | `get_feed_posts` | Newest posts from up to 5 of the feeds in [`sources.json`](sources.json) |
| Internet | `search_hn_stories` | Recent Hacker News stories for a keyword |
| Internet | `get_hf_trending_papers` | Popular papers on Hugging Face |
| Internet | `get_new_github_repos` | Most-starred new GitHub repos for a topic |
| Database: create | `save_items` | Saves chosen items under today's date |
| Database: read | `read_items` | Returns the items saved on a day |
| Database: update | `update_item` | Changes an item's top pick or adds a note |
| Database: delete | `delete_item` | Deletes one item, after you approve |
| UI | `show_dashboard` | Shows a day's items on a Prefab page |

The dashboard tab keeps working after the agent ends, but it can't be reloaded. Ask for it again instead.

## Safety

- **Approval:** before deleting, a card opens in your browser and names the exact item. If you decline, or don't answer within 2 minutes, nothing is deleted.
- **Read-only:** with `--read-only`, the server refuses to save, update or delete, and SQLite blocks changes too. The LLM can't get around this.
- **Limits:** only links that a tool really returned can be saved. Values from websites or the LLM are never run as SQL.
- **Errors:** every error tells the LLM what to do next, such as "Call read_items to see the saved links, then try again."

## Examples

These logs are from assignment 3, before the MCP server and the database. `save_to_daily_file` is now called `save_items`. Each log shows the question, every LLM reply, tool call and result, and the final answer.

| Question | Tools the agent used, in order | Log |
|---|---|---|
| What's new in AI agents this week? Give me the top 5 across papers, HN, GitHub and blogs, and mark the 3 best. | `search_hn_stories`, `get_hf_trending_papers`, `get_new_github_repos`, `save_to_daily_file` | [example-1](logs/example-1.txt) |
| The same question again, with a new system prompt | `search_hn_stories`, `get_new_github_repos`, `get_hf_trending_papers`, `save_to_daily_file` | [example-2](logs/example-2.txt) |
| Any hacker news stories about AGI in past hour which are worth reading? if no say so | `search_hn_stories`, `save_to_daily_file` | [example-3](logs/example-3.txt) |
| what is hot in ai right now in past 1 hour? | `search_hn_stories`, `save_to_daily_file` | [run-1](logs/run-1.txt) |
| What is hot in AI today on HN, blogs and GitHub? | `search_hn_stories`, `get_feed_posts`, `get_new_github_repos`, `save_to_daily_file` | [run-2](logs/run-2.txt) |
| Search HN, papers and GitHub, then read all 14 feeds, 5 at a time (full question in the log) | `search_hn_stories`, `get_hf_trending_papers`, `get_new_github_repos`, `get_feed_posts` three times, `save_to_daily_file` | [run-3](logs/run-3.txt) |
| What are the biggest LLM stories this week? With 10 feeds named (full question in the log) | `search_hn_stories`, `get_hf_trending_papers`, `get_new_github_repos`, `save_to_daily_file` | [run-4](logs/run-4.txt) |
| Find most talked topic today about AI | `search_hn_stories`, `save_to_daily_file` | [run-5](logs/run-5.txt) |

- In example 1, the LLM made up a tool result. The code ignored it and ran the real tool.
- In example 2, the second run of the day, 3 of the 5 items were duplicates and were not saved twice.
- Examples 1 and 2 skipped the blogs, so the code now tells the LLM once if it skips a source the question names. In run 2 the LLM read the blogs without being told.
- Run 3 read all 17 sources. The LLM made up a tool result once and sent bad JSON once, and the code handled both.
- Run 4 skipped the 10 feeds the question named. The code now checks for feed names too. That fix is newer than these logs.

## Tests

These use made-up replies and websites, so they need no key or network. `test_mcp_server.py` holds the contract tests: they call the server through a real MCP client, without an LLM.

```
python -m unittest
```

## Docs

- [PRD](docs/PRD.md)
- [Sources to read manually](READ_MANUALLY.md)
