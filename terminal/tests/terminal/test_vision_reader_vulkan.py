"""The picture reader's name in a run config when the engine in use is the AMD Vulkan one, or was changed between HIP and Vulkan after setup."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import setup
from serve.server_parts import http_api
from strata_control import engine_component as ec

EXT = ".exe" if os.name == "nt" else ""


class ReaderFollowsTheEngine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def package(self, name, *readers):
        d = self.root / "engine" / name
        d.mkdir(parents=True)
        for f in ("strata", *readers):
            (d / (f + EXT)).write_bytes(b"x")
        (d / ec.MANIFEST).write_text("{}", encoding="utf-8")
        return d

    @staticmethod
    def config(reader):
        return {"vision": {"exe": f"component:strata-engine/{reader}", "cpu_exe": "component:strata-engine/strata-vision", "mmproj": "m.gguf", "gpu": True}}

    def test_setup_names_the_vulkan_reader(self):
        d = self.package("vk", "strata-vision", "strata-vision-vulkan")
        self.assertEqual(setup.vision_component_ref(d / ("strata-vision-vulkan" + EXT), d, exe_ref="component:strata-engine"), "component:strata-engine/strata-vision-vulkan")
        with mock.patch.object(ec, "resolve", return_value=SimpleNamespace(exe=d / ("strata" + EXT), root=d, version="0.1.98")):
            self.assertEqual(Path(ec.expand("component:strata-engine/strata-vision-vulkan", {"backend": "vulkan"}, full=False)), d / ("strata-vision-vulkan" + EXT))

    def test_changed_between_hip_and_vulkan(self):
        vk = self.package("vk", "strata-vision", "strata-vision-vulkan")
        hip = self.package("hip", "strata-vision", "strata-vision-hip")
        for engine, saved, used in ((vk, "strata-vision-hip", "strata-vision-vulkan"), (hip, "strata-vision-vulkan", "strata-vision-hip"), (vk, "strata-vision-vulkan", "strata-vision-vulkan")):
            v = http_api.with_current_reader(self.config(saved), engine)["vision"]
            self.assertEqual((Path(v["exe"]), Path(v["cpu_exe"]), v["gpu"]), (engine / (used + EXT), engine / ("strata-vision" + EXT), True))

    def test_an_engine_with_the_cpu_reader_only(self):
        d = self.package("vk", "strata-vision")
        v = http_api.with_current_reader(self.config("strata-vision-hip"), d)["vision"]
        self.assertEqual((Path(v["exe"]), v["gpu"]), (d / ("strata-vision" + EXT), False))
        self.assertNotIn("cpu_exe", v)

    def test_an_engine_without_a_reader(self):
        cfg = self.config("strata-vision-hip")
        self.assertEqual(http_api.with_current_reader(cfg, self.package("vk"))["vision"], cfg["vision"])


if __name__ == "__main__":
    unittest.main()
