"""Two models can share a launch name (Qwen4 Compact and NemoChonk Compact at 32K are both `compact-32k`).  The Drafting word of the one's saved launch is not the other's: a first
NemoChonk start after a Qwen4 one took over the "off" that Qwen4's run config always holds, so setup installed it with drafting off for good.  Nothing real is used."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_cli.launch import runner as R  # noqa: E402


class WordOfAnotherModel(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        p = mock.patch.object(R, "launch_dir", lambda create=True: self.dir)
        p.start()
        self.addCleanup(p.stop)

    def word(self, family: str, saved: str, choices: dict | None) -> str | None:
        """The Drafting word a start of `family` with no word gets when launch/compact-32k.json says `saved`."""
        (self.dir / "compact-32k.json").write_text(json.dumps({"drafting": saved}), encoding="utf-8")
        if choices is not None:
            (self.dir / "compact-32k.choices.json").write_text(json.dumps(choices), encoding="utf-8")
        s = types.SimpleNamespace(family=family, model="Compact", drafting=None, custom_id=None)
        catalog = types.SimpleNamespace(tag_of=lambda *a: "compact", installed_config=lambda tag: None)
        run = types.SimpleNamespace(s=s, name="compact-32k", catalog=catalog, is_nemochonk=lambda: family == "nemochonk")
        R.Runner.keep_saved_off(run)
        R.Runner.keep_saved_word(run)
        return s.drafting

    def test_another_models_off_is_not_taken_over(self):
        self.assertIsNone(self.word("nemochonk", "off", {"family": "qwen4-35b-a3b", "model": "Compact"}))

    def test_another_models_word_is_not_taken_over(self):
        self.assertIsNone(self.word("qwen", "mtp", {"family": "swift", "model": "Compact"}))

    def test_the_same_models_off_still_holds(self):
        self.assertEqual(self.word("nemochonk", "off", {"family": "nemochonk", "model": "Compact"}), "off")

    def test_a_launch_with_no_choices_file_is_kept_as_before(self):
        self.assertEqual(self.word("nemochonk", "off", None), "off")


if __name__ == "__main__":
    unittest.main()
