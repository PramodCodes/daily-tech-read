"""Tests for build_site.py. They need no key and no network.

Run:  python -m unittest test_build_site
"""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import build_site
import database
from database import Item


class BuildSite(unittest.TestCase):
    """Each test gets its own empty database and output folder."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.site = Path(folder.name) / "_site"
        for target, name, value in ((database, "DB_FILE", Path(folder.name) / "test.db"),
                                    (database, "OLD_DIGESTS", Path(folder.name) / "digests"),
                                    (build_site, "SITE_FOLDER", self.site)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def save(self, day, *items):
        with database.open_db() as db:
            database.save(db, list(items), day)

    def read(self, name):
        return (self.site / name).read_text(encoding="utf-8")

    def test_newest_day_is_the_home_page_and_every_day_is_linked(self):
        for number in range(1, 8):  # more than the 5 days that last_days returns
            self.save(f"2027-01-0{number}", Item(f"Story {number}", f"https://a.com/{number}", ["HN"]))
        self.assertEqual(build_site.build(), 7)
        home = self.read("index.html")
        self.assertIn("Story 7", home)
        self.assertNotIn("Story 1", home)
        for number in range(1, 8):
            self.assertIn(f'href="2027-01-0{number}.html"', home)
            self.assertIn(f"Story {number}", self.read(f"2027-01-0{number}.html"))

    def test_top_picks_come_first(self):
        self.save("2027-01-01", Item("Plain", "https://a.com/1"), Item("Best", "https://a.com/2", top_pick=True))
        build_site.build()
        home = self.read("index.html")
        self.assertLess(home.index("Best"), home.index("Plain"))

    def test_text_from_websites_cannot_become_html_or_a_script_link(self):
        self.save("2027-01-01",
                  Item("<script>x</script> {title}", 'https://a.com/"><b>', ["<i>HN"], "<img src=x>"),
                  Item("Bad link", "javascript:alert(1)"))
        build_site.build()
        home = self.read("index.html")
        for bad in ("<script", "<img", "<i>", '"><b>', "javascript:"):
            self.assertNotIn(bad, home)
        self.assertIn("&lt;script&gt;x&lt;/script&gt; {title}", home)

    def test_notes_are_not_published(self):
        self.save("2027-01-01", Item("Story", "https://a.com/1", notes=["my private note"]))
        build_site.build()
        self.assertNotIn("my private note", self.read("index.html"))

    def test_nothing_saved_keeps_the_old_site(self):
        self.site.mkdir()
        (self.site / "index.html").write_text("old")
        self.assertEqual(build_site.build(), 0)
        self.assertEqual(self.read("index.html"), "old")


if __name__ == "__main__":
    unittest.main()
