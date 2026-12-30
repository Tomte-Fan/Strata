"""An engine the person chose beside an unproven one from the feed: its crash does not switch engines, its answers prove nothing (serve/server.py _serves_unproven)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serve import server
from strata_control import engine_component as ec, shape_engine

OLD, NEW, OWN = "0.1.97-linux-x86_64-hip-rx7900", "0.1.98-linux-x86_64-hip-rx7900", "0.1.98-linux-x86_64-hip-local"


class RollbackLeavesAnotherEngineAlone(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.components = Path(tmp.name) / "components"
        patch = mock.patch.object(ec, "components_dir", return_value=self.components)
        patch.start()
        self.addCleanup(patch.stop)
        self.place = shape_engine.root("nemochonk", self.components)
        for name in (OLD, NEW, OWN):
            d = ec.engine_dir(self.place) / name
            d.mkdir(parents=True)
            (d / ec.MANIFEST).write_text(json.dumps({"component": "strata-nemochonk"}), encoding="utf-8")
            (d / "strata-nemochonk").write_bytes(b"x")
        shape_engine.mark_unproven("nemochonk", NEW, "0.1.98", previous_folder=OLD, components=self.components)

    def service(self, folder):
        svc = server.Service.__new__(server.Service)
        exe = str(ec.engine_dir(self.place) / folder / "strata-nemochonk")
        svc.engine = SimpleNamespace(exe=exe, spawn=(exe, ["--prefill-chunk", "4096"], None, None, {}), info={})
        svc._engine_shape, svc.family, svc.backend = "nemochonk", "nemochonk", "hip"
        return svc

    def state(self):
        return json.loads((self.place / ec.UPDATE_STATE).read_text(encoding="utf-8"))["engine"]

    def test_the_chosen_engine_crashes(self):
        before = self.state()
        self.assertIsNone(self.service(OWN)._maybe_rollback_unproven_shape("engine exited with code -6 (SIGABRT)"))
        self.assertEqual(self.state(), before)                       # no pin on the old package, and the new one stays unproven

    def test_the_chosen_engine_answers_a_long_prompt(self):
        self.assertFalse(self.service(OWN)._maybe_promote_unproven_shape(100_000))
        self.assertEqual(self.state()["unproven"]["folder"], NEW)

    def test_the_unproven_engine_still_goes_back(self):
        with mock.patch.object(ec, "expand", return_value=str(ec.engine_dir(self.place) / OLD / "strata-nemochonk")):
            res = self.service(NEW)._maybe_rollback_unproven_shape("engine exited with code -11 (SIGSEGV)")
        self.assertTrue(res["rolled_back"])
        self.assertEqual(self.state()["pinned"], OLD)

    def test_the_unproven_engine_is_still_promoted(self):
        self.assertTrue(self.service(NEW)._maybe_promote_unproven_shape(100_000))
        self.assertNotIn("unproven", self.state())


if __name__ == "__main__":
    unittest.main()
