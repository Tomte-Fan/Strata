"""NemoChonk-Nano-95B-A7B on the AMD Vulkan engine (engine/vulkan/nemochonk: `strata-nemochonk` added with `strata components add-build ... --backend vulkan`): the same --serve line
protocol and flags as the HIP engine, but no pictures yet (INFO images=0).  A start on it plans no Vision shard: the launcher resolves pictures to off and says so when they were asked for,
setup fetches no Vision shard and writes no picture keys.  It drafts with DMTP-5 (`--dmtp5 FILE`, lossless) by its own rule (nemochonk_family.vulkan_default_dmtp5): on `--mtp on` on any
card, and with nothing said only on the RX 7900 XTX, where it was measured faster (12-22).  With nothing said on the RX 9070 XT / RX 6900 XT class it drafts with LOOK alone (`--spec 1`,
no file: nemochonk_family.vulkan_default_look, the key LOOK_CONFIG_KEY; measured best there 12-23).  The HIP engine's rules are unchanged."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sparse_sized import sparse_sized

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import setup as strata_setup
from strata_cli.launch import runner as R, settings as S
from strata_control import nemochonk_family as F


def ns(**kw):
    base = dict(yes=True, build=False, model=None, gguf_dir=None, models_dir=None, backend=None, context=None, vision=None, kv=None, tier=None, mtp=None, effort=None, parallel=None,
                rope_scaling=None, rope_scale=None, resident_budget_gib=None, low_ram=None, vram_budget_gib=None, cpu_coexec=None, host=None, api_key=None, browser=None, gpu=None, gpus=None,
                custom_label=None, data_dir=None, port=None, family=None)
    base.update(kw)
    return argparse.Namespace(**base)


class Engine(unittest.TestCase):
    def test_vulkan_engine_reads_the_package_a_start_resolves(self):
        from strata_control import engine_component as ec, shape_engine
        with tempfile.TemporaryDirectory() as td:
            comps = Path(td)
            self.assertFalse(F.vulkan_engine(comps))
            engines = shape_engine.root(F.SHAPE, comps) / "engine"

            def package(name: str, backend: str, local: bool) -> None:
                folder = engines / name
                folder.mkdir(parents=True)
                (folder / F.EXE).write_bytes(b"x")
                (folder / ec.MANIFEST).write_text(json.dumps({
                    "schema_version": 2, "id": F.COMPONENT, "name": F.COMPONENT, "shape": F.SHAPE, "version": name.split("-")[0], "platform": ec.host_platform(),
                    "backend": backend, "archs": ["spirv"] if backend == "vulkan" else ["gfx1100"], "min_driver": {}, "build_id": "t", "min_runtime": None, "entrypoint": F.EXE,
                    "files": [{"path": F.EXE, "sha256": "0" * 64, "bytes": 1}], "signature": None, "local": local}), encoding="utf-8")

            package("0.1.85-vk-local", "vulkan", True)
            self.assertFalse(F.vulkan_engine(comps))                                                   # a local build nobody chose is not used
            (shape_engine.root(F.SHAPE, comps) / ".updates").mkdir(parents=True)
            (shape_engine.root(F.SHAPE, comps) / ec.UPDATE_STATE).write_text(json.dumps({"engine": {"pinned": "0.1.85-vk-local"}}), encoding="utf-8")
            self.assertTrue(F.vulkan_engine(comps))                                                    # chosen (add-build pins it)
            package("0.1.86-hip", "hip", False)
            self.assertTrue(F.vulkan_engine(comps))                                                    # the pin wins over a newer released engine
            (shape_engine.root(F.SHAPE, comps) / ec.UPDATE_STATE).write_text(json.dumps({"engine": {}}), encoding="utf-8")
            self.assertFalse(F.vulkan_engine(comps))                                                   # `use newest`: the released HIP engine


class LookRule(unittest.TestCase):
    """nemochonk_family.vulkan_default_look: LOOK drafting alone by default on a 16 GB gfx1030 card (RX 6900 XT), however the card is named (setup
    names a card with no product name by its chip on Linux); never on the RX 7900 XTX or RX 9070 XT (DMTP-5 there) or a card that was not measured."""

    def test_the_cards(self):
        cases = (({"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "vram_gb": 15.98}, False),    # DMTP-5 is its default
                 ({"name": "AMD Radeon RX 9070 series / AI PRO R9700 (gfx1201)", "vram_gb": 15.92}, False),
                 ({"name": "AMD Radeon RX 6900 XT", "arch": "gfx1030", "vram_gb": 16.0}, True),
                 ({"name": "AMD Radeon RX 6800 / 6900 series (gfx1030)", "vram_gb": 15.98}, True),
                 ({"name": "AMD Radeon RX 6900 XT", "vram_gb": 16.0}, True),                          # named, no chip given
                 ({"name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}, False),    # the same chip with 32 GB: not measured
                 ({"name": "AMD Radeon PRO W6800", "arch": "gfx1030", "vram_gb": 32.0}, False),
                 ({"name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 23.98}, False),    # DMTP-5 is its default
                 ({"name": "AMD Radeon RX 7900 XT", "arch": "gfx1100", "vram_gb": 20.0}, False),
                 ({"name": "AMD Radeon RX 9060 XT", "arch": "gfx1200", "vram_gb": 16.0}, False),
                 ({"name": "AMD Radeon RX 7800 XT", "arch": "gfx1101", "vram_gb": 16.0}, False),
                 ({"name": "AMD Radeon RX 6700 XT", "arch": "gfx1031", "vram_gb": 12.0}, False),
                 ({"name": "AMD GPU 0"}, False), (None, False))
        for card, want in cases:
            with self.subTest(card=card):
                self.assertIs(F.vulkan_default_look(card), want)
                if card:
                    self.assertFalse(F.vulkan_default_look(card) and F.vulkan_default_dmtp5(card))
        self.assertTrue(F.vulkan_default_dmtp5({"name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 23.98}))     # unchanged
        for card, want in (({"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "vram_gb": 15.98}, True), ({"name": "AMD Radeon RX 9070 series / AI PRO R9700 (gfx1201)", "vram_gb": 15.92}, True),
                           ({"name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0}, True), ({"name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}, False),
                           ({"name": "AMD Radeon RX 9070 XT", "arch": "gfx1201"}, False), ({"name": "AMD Radeon RX 6900 XT", "arch": "gfx1030", "vram_gb": 16.0}, False)):
            with self.subTest(dmtp5=card):
                self.assertIs(F.vulkan_default_dmtp5(card), want)

    def test_the_cards_total_memory_decides_not_what_a_desktop_leaves_free(self):
        """0.2.44 judges the drafter by `total_vram_gb`; the launcher's default and the plan must agree on the AMD Vulkan engine too."""
        from strata_control import nemochonk_fit as fit
        for name, gfx, free, total, look, dmtp5 in (("AMD Radeon RX 7900 XTX", "gfx1100", 21.0, 23.98, False, True), ("AMD Radeon RX 9070 XT", "gfx1201", 14.0, 15.92, False, True),
                                                    ("AMD Radeon RX 6900 XT", "gfx1030", 14.0, 15.98, True, False)):
            with self.subTest(name):
                card = {"name": name, "gfx": gfx, "vram_gb": free, "total_vram_gb": total}
                plan = fit.plan(F.DEFAULT_BUILD, [free], 128.0, vision=False, backend="hip", card=card, vulkan=True)
                self.assertEqual((bool(plan["look"]), bool(plan["dmtp5"])), (look, dmtp5))
                self.assertIs(fit.default_look([card]), look)
                self.assertIs(fit.default_drafting(F.DEFAULT_BUILD, [card], 128.0, backend="hip", vision=False, vulkan=True), dmtp5)


class Launch(unittest.TestCase):
    def test_the_picture_choice_resolves_to_off_on_the_vulkan_engine(self):
        for asked in ("on", None):
            with self.subTest(asked=asked):
                r = object.__new__(R.Runner)
                r.s = S.LaunchSettings(family="nemochonk", vision=asked)
                with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(F, "vulkan_engine", return_value=True), \
                        mock.patch.object(R.Runner, "is_native_strata_family", return_value=True), mock.patch.object(R, "pick_row", return_value=None), \
                        mock.patch.object(R.Runner, "catalog", new_callable=mock.PropertyMock, return_value=mock.Mock()):
                    self.assertEqual(r.resolved_vision(), "off")
                    self.assertEqual(r.vision_word(), "no")

    def test_the_hip_engine_keeps_its_pictures(self):
        r = object.__new__(R.Runner)
        r.s = S.LaunchSettings(family="nemochonk", vision="on")
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(F, "vulkan_engine", return_value=False), \
                mock.patch.object(R.Runner, "nemochonk_vision_device", return_value="cpu"):
            self.assertEqual(r.resolved_vision(), "cpu")

    def test_the_notices_say_it_when_pictures_were_asked_for(self):
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="on")
        with mock.patch.object(F, "vulkan_engine", return_value=True), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
            self.assertIn("This AMD Vulkan engine reads no pictures", text)
            off = S.LaunchSettings(family="nemochonk", model="Compact", vision="off")
            text = " | ".join(n.text for n in S.check_nemochonk(off, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
            self.assertNotIn("Vulkan", text)
        with mock.patch.object(F, "vulkan_engine", return_value=False), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
            self.assertNotIn("Vulkan", text)                                                           # the HIP engine reads pictures: nothing said

    def test_the_fit_notice_plans_no_picture_reader_on_the_vulkan_engine(self):
        """Compact on a 12 GB card with 32 GB of RAM: with a picture reader held in the plan part of the experts is read from the SSD, without it they fit in video memory and RAM.  This
        engine reads no pictures, so with the default pictures (or pictures asked for) it is not told "It runs, slowly"."""
        def notices(vision, vulkan: bool) -> str:
            s = S.LaunchSettings(family="nemochonk", model="Compact", vision=vision)
            with mock.patch.object(F, "vulkan_engine", return_value=vulkan), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                return " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=12.0, ram_gb=32.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 12.0}]))
        for vision in (None, "on"):
            with self.subTest(vision=vision):
                self.assertNotIn("SSD", notices(vision, vulkan=True))


class TwoCards(unittest.TestCase):
    def test_the_vulkan_engine_is_planned_on_the_lead_card(self):
        """Two AMD cards: the HIP engine gets its peer pool, the Vulkan engine (which has none) the lead card, and the plan says so."""
        from strata_control import nemochonk_fit
        gpus = [{"index": 0, "vendor": "amd", "vram_gb": 24.0}, {"index": 1, "vendor": "amd", "vram_gb": 16.0}]
        hip = nemochonk_fit.launch_plan("Compact", gpus, 128.0, backend="hip")
        self.assertIn("--peer-pool", hip["args"])
        vk = nemochonk_fit.launch_plan("Compact", gpus, 128.0, backend="hip", vulkan=True)
        self.assertNotIn("--peer-pool", vk["args"])
        self.assertNotIn("--peer-device", vk["args"])
        self.assertTrue(any("one card" in w for w in vk["warnings"]), vk["warnings"])


class Pictures(unittest.TestCase):
    """An AMD Vulkan engine that declares its picture reader (nemochonk_family.VULKAN_PICTURES_FEATURE)."""

    def test_only_an_engine_that_declares_them_reads_pictures(self):
        for backend, features, want in (("vulkan", [F.VULKAN_PICTURES_FEATURE], True), ("vulkan", [], False), ("vulkan", None, False), ("hip", [F.VULKAN_PICTURES_FEATURE], False)):
            with self.subTest(backend=backend, features=features), tempfile.TemporaryDirectory(prefix="strata-nemo-pic-") as td:
                raw = {"backend": backend, **({} if features is None else {"features": features})}
                item = mock.Mock(root=Path(td), local=True, backend=backend, raw=raw)
                with mock.patch("strata_control.shape_engine.installed", return_value=[item]), mock.patch("strata_control.engine_component.pinned_folder", return_value=Path(td).name):
                    self.assertIs(F.vulkan_pictures(), want)
                    self.assertIs(F.vulkan_engine(), backend == "vulkan")
                (Path(td) / "engine-component.json").write_text(json.dumps(raw), encoding="utf-8")
                self.assertIs(F.vulkan_exe_pictures(str(Path(td) / F.EXE)), bool(features))
        with mock.patch("strata_control.shape_engine.installed", return_value=[]):
            self.assertIs(F.vulkan_pictures(), False)
        self.assertIs(F.vulkan_exe_pictures(None), False)

    def test_the_plan_puts_the_reader_in_ram_and_keeps_the_cards_experts(self):
        from strata_control import nemochonk_fit as fit
        card = {"vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0}
        kw = dict(backend="hip", card=card, vulkan=True)
        on, off = (fit.plan("Compact", [24.0], 128.0, vision=v, **kw) for v in (True, False))
        self.assertEqual(on["vision_device"], "gpu")
        self.assertIn("no video memory", on["vision_words"])
        self.assertEqual(on["vram_use_gib"], off["vram_use_gib"])
        self.assertAlmostEqual(on["vision_ram_gib"], F.gib_of(F.VISION_FILE), places=2)
        self.assertEqual(fit.plan("Compact", [24.0], 128.0, vision=True, vision_device_choice="cpu", **kw)["vision_device"], "cpu")

    def test_launch_reads_pictures_on_the_card(self):
        for asked, want in (("on", "gpu"), ("cpu", "cpu"), ("gpu", "gpu"), ("off", "off")):
            with self.subTest(asked=asked):
                r = object.__new__(R.Runner)
                r.s = S.LaunchSettings(family="nemochonk", vision=asked)
                r._catalog = mock.Mock()
                r._catalog.computer.return_value = mock.Mock(usable_gpus=[], gpus=[], main_vram_gb=24.0)
                with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(F, "vulkan_engine", return_value=True), \
                        mock.patch.object(F, "vulkan_pictures", return_value=True):
                    self.assertEqual(r.resolved_vision(), want)

    def test_nothing_is_said_against_pictures(self):
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="on")
        with mock.patch.object(F, "vulkan_engine", return_value=True), mock.patch.object(F, "vulkan_pictures", return_value=True), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
        self.assertNotIn("Vulkan", text)

    def test_setup_writes_the_picture_keys(self):
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}), mock.patch.object(F, "vulkan_pictures", return_value=True):
            home_dir = Path(td)
            case = Install()
            case.prepare(home_dir, vision_file=True)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="off")
            self.assertEqual(case.run_install(a, home_dir, True), 0)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertIn("--vision", cfg["args"])
            self.assertEqual(cfg[F.VISION_DEVICE_KEY], "gpu")
            self.assertGreater(cfg[F.VISION_RAM_KEY], 1.0)

    def test_add_build_records_what_the_program_says(self):
        from strata_control import local_engine as L
        with tempfile.TemporaryDirectory(prefix="strata-nemo-feat-") as td:
            exe = Path(td) / F.EXE
            for body, want in (("echo nemochonk_pictures\necho something_else", [F.VULKAN_PICTURES_FEATURE]), ("echo no command >&2; exit 1", [])):
                exe.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
                exe.chmod(0o755)
                self.assertEqual(L._nemochonk_features(exe, Path(td)), want)


class Install(unittest.TestCase):
    def run_install(self, a, home_dir, vulkan: bool, gpu: dict | None = None):
        engine_dir = home_dir / "engine-nemochonk"
        engine_dir.mkdir(exist_ok=True)
        exe = engine_dir / F.EXE
        exe.write_bytes(b"stub")
        gpu = gpu or {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "vram_gb": 24.0, "count": 1}
        with mock.patch.object(strata_setup, "home", return_value=home_dir), mock.patch.object(strata_setup, "pip_install"), \
                mock.patch.object(strata_setup, "nemochonk_backend", return_value="hip"), mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                mock.patch.object(strata_setup, "engine_step", return_value=(None, engine_dir, {"version": "1", "component": "strata-nemochonk"}, [], gpu, "none")), \
                mock.patch.object(strata_setup, "engine_exe", return_value=str(exe)), mock.patch.object(strata_setup, "data_folder_for", return_value=(home_dir / "data", False)), \
                mock.patch.object(strata_setup, "free_gb", return_value=900.0), mock.patch.object(strata_setup, "hy4_pc", return_value=(24.0, 128.0, False)), \
                mock.patch.object(strata_setup, "verify_sha256"), mock.patch.object(strata_setup, "done", return_value=True), \
                mock.patch.object(strata_setup, "download", side_effect=AssertionError("nothing is fetched in this test")), \
                mock.patch("builtins.input", side_effect=AssertionError("no input with --yes")):
            return strata_setup.install_nemochonk(a, F.FAMILY, gpu, True, [], None, [], 8080, 128.0, None)

    def prepare(self, home_dir, vision_file: bool, dmtp5_file: bool = False):
        folder = home_dir / "models" / F.FAMILY
        (folder / "tokenizer").mkdir(parents=True)
        with open(folder / F.MODEL_FILES["Compact"], "wb") as f:
            sparse_sized(f, F.FILES[F.MODEL_FILES["Compact"]][0])
        if vision_file:
            with open(folder / F.VISION_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.VISION_FILE][0])
        if dmtp5_file:
            with open(folder / F.DMTP5_FILE, "wb") as f:
                sparse_sized(f, F.FILES[F.DMTP5_FILE][0])
        for n in F.TOKENIZER_NEEDED:
            (folder / "tokenizer" / n).write_text("{}", encoding="utf-8")
        return folder

    def test_the_vulkan_engine_gets_no_picture_keys_and_hip_keeps_them(self):
        for vulkan in (True, False):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                home_dir = Path(td)
                folder = self.prepare(home_dir, vision_file=True)                                      # the Vision shard is already here: HIP uses it without a download
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="yes", mtp="off")
                self.assertEqual(self.run_install(a, home_dir, vulkan), 0)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg["backend"], "hip")                                                # the run config's word for an AMD card; the folder tells the engines apart
                if vulkan:
                    self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"])
                    for key in (F.VISION_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY):
                        self.assertNotIn(key, cfg)
                else:
                    self.assertIn(F.VISION_CONFIG_KEY, cfg)

    RX6900 = {"index": 0, "name": "AMD Radeon RX 6900 XT", "vendor": "amd", "arch": "gfx1030", "vram_gb": 16.0, "count": 1}
    RX9070 = {"index": 0, "name": "AMD Radeon RX 9070 series / AI PRO R9700 (gfx1201)", "vendor": "amd", "arch": "gfx1201", "vram_gb": 15.98, "count": 1}     # setup's name with no product name (Linux)
    RX7900XT = {"index": 0, "name": "AMD Radeon RX 7900 XT", "vendor": "amd", "arch": "gfx1100", "vram_gb": 20.0, "count": 1}

    def test_lookup_drafting_by_default_on_the_rx_6900_xt(self):
        """Nothing said on an RX 6900 XT: LOOK drafting alone, the key and no DMTP5 file (download fails this test), and the plan says so.  `--mtp on` there: DMTP-5 (which drafts
        with LOOK), no LOOK key.  `--mtp off`: no drafting at all, the person's Off.  The RX 7900 XTX and RX 9070 XT draft with DMTP-5; an RX 7900 XT (not measured) stays plain."""
        import contextlib
        import io
        for gpu, mtp, want in ((self.RX9070, None, "dmtp5"), (self.RX6900, None, "look"), (self.RX9070, "on", "dmtp5"), (self.RX6900, "off", "off"), (self.RX9070, "off", "off"),
                               (None, None, "dmtp5"), (self.RX7900XT, None, "plain")):
            with self.subTest(gpu=(gpu or {}).get("name", "RX 7900 XTX"), mtp=mtp), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, \
                    mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                home_dir = Path(td)
                self.prepare(home_dir, vision_file=False, dmtp5_file=want == "dmtp5")
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp=mtp)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(self.run_install(a, home_dir, True, gpu), 0)
                text = out.getvalue()
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertNotIn("--spec", cfg["args"])                                                # the key, not a flag: serve makes --spec 1 on the Vulkan engine only
                self.assertIs(cfg.get(F.LOOK_CONFIG_KEY), True if want == "look" else None)
                self.assertEqual("--dmtp5" in cfg["args"], want == "dmtp5")
                self.assertEqual(F.VULKAN_LOOK_WORDS in text, want == "look")
                self.assertEqual("drafting (lookup): on (no download)" in text, want == "look")
                if want == "off":
                    self.assertIs(cfg.get("mtp"), False)
                    self.assertIn(F.VULKAN_DRAFTING_SAID_OFF_WORDS, text)
                else:
                    self.assertNotIn("mtp", cfg)
                if want == "plain":
                    self.assertIn(F.VULKAN_DRAFTING_OFF_WORDS, text)

    def test_setup_run_again_with_nothing_said_forgets_the_earlier_word(self):
        """setup on the Vulkan engine with `--mtp on`, then again with nothing said: the person's word does not come back with carry_over (the start's card decides again)."""
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            home_dir = Path(td)
            self.prepare(home_dir, vision_file=False, dmtp5_file=True)
            for mtp, want in (("on", "on"), (None, None)):
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp=mtp)
                self.assertEqual(self.run_install(a, home_dir, True, self.RX6900), 0)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                self.assertEqual(cfg.get(F.VULKAN_DRAFTING_SAID_KEY), want)

    def test_the_vulkan_engine_drafts_by_its_own_rule(self):
        """The Vulkan engine drafts with the DMTP5 shard (--dmtp5 FILE and the key, as the HIP engine): with nothing said on the RX 7900 XTX (measured faster there), on `--mtp on` on any
        card, also an RX 6900 XT that the HIP engine does not draft on.  With nothing said on the RX 6900 XT nothing drafts and nothing is fetched (download fails this test).  `--mtp off` is
        the person's Off.  The person's word is never saved as an Off when it was only the card's default."""
        for mtp, gpu, drafts in ((None, None, True), ("on", None, True), ("on", self.RX6900, True), (None, self.RX6900, False), ("off", None, False)):
            with self.subTest(mtp=mtp, gpu=(gpu or {}).get("name", "RX 7900 XTX")), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, \
                    mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                home_dir = Path(td)
                folder = self.prepare(home_dir, vision_file=False, dmtp5_file=drafts)
                a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp=mtp)
                self.assertEqual(self.run_install(a, home_dir, True, gpu), 0)
                cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
                if drafts:
                    self.assertEqual(cfg["args"][cfg["args"].index("--dmtp5") + 1], str(folder / F.DMTP5_FILE))
                    self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(folder / F.DMTP5_FILE))
                else:
                    self.assertNotIn("--dmtp5", cfg["args"])
                    self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
                self.assertIs(cfg.get(F.LOOK_CONFIG_KEY), True if (mtp, gpu) == (None, self.RX6900) else None)       # LOOK alone on the RX 6900 XT with nothing said
                self.assertEqual(cfg.get(F.VULKAN_DRAFTING_SAID_KEY), mtp)          # the person's word, kept for a start on another card; nothing said: none (the start's card decides)
                if mtp == "off":
                    self.assertIs(cfg.get("mtp"), False)
                else:
                    self.assertNotIn("mtp", cfg)

    def test_the_engines_limit_is_not_saved_as_the_persons_off(self):
        """The Vulkan engine does not draft with DMTP-5 by default on an RX 6900 XT (LOOK alone is its default there), but that is not the person's Off: no "mtp": false is written, so a
        later setup with the HIP engine on an RDNA4 card drafts by default.  An explicit `--mtp off` is still the person's Off."""
        rdna4 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "vendor": "amd", "arch": "gfx1201", "vram_gb": 31.9, "count": 1}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            home_dir = Path(td)
            self.prepare(home_dir, vision_file=False, dmtp5_file=True)                                 # the DMTP5 shard is here: the HIP run uses it without a download
            cfg_path = home_dir / "strata-nemochonk-compact.json"
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no")
            self.assertEqual(self.run_install(a, home_dir, True, self.RX6900), 0)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn("mtp", cfg)
            self.assertIs(cfg[F.LOOK_CONFIG_KEY], True)                                              # LOOK drafting alone, no file
            self.assertIsNone(a.mtp)                                                                   # the person's word is left as it was
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no")
            self.assertEqual(self.run_install(a, home_dir, False, rdna4), 0)                           # the HIP engine pinned again: drafting is the default on RDNA4
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("--dmtp5", cfg["args"])
            self.assertIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn("mtp", cfg)
            self.assertNotIn(F.LOOK_CONFIG_KEY, cfg)                                                   # carried over from the Vulkan setup, dropped
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp="off")
            self.assertEqual(self.run_install(a, home_dir, True, rdna4), 0)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIs(cfg.get("mtp"), False)                                                       # the person's own Off is kept
            self.assertNotIn(F.LOOK_CONFIG_KEY, cfg)


class Adopt(unittest.TestCase):
    """`strata launch --model-path` writes the run config itself (adopt.plan).  On the AMD Vulkan engine it writes what setup writes there: no Vision file, flag or key, even with
    the shard beside the pack; with `--mtp on` the DMTP5 shard, as on the HIP engine.  The HIP engine keeps both."""

    def test_the_vulkan_engine_gets_the_drafter_and_no_picture_keys(self):
        from strata_cli.launch import adopt
        for vulkan in (True, False):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                folder = Install.prepare(Install(), Path(td), vision_file=True, dmtp5_file=True)
                cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=folder, data_dir=Path(td) / "data", src=Path(td), context=65536, kv=None,
                                           model_name="nemochonk-compact", family_def={}, log=Path(td) / "x.log", backend="hip", vram_gb=24.0, ram_gb=64.0, drafting="on")
                self.assertEqual(problems, [])
                self.assertEqual(cfg["backend"], "hip")
                keys = (F.DMTP5_CONFIG_KEY, F.VISION_CONFIG_KEY, F.VISION_DEVICE_KEY, F.VISION_RAM_KEY)
                if vulkan:
                    self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536", "--dmtp5", str(folder / F.DMTP5_FILE)])
                    self.assertEqual(cfg[F.DMTP5_CONFIG_KEY], str(folder / F.DMTP5_FILE))
                    for key in keys[1:]:
                        self.assertNotIn(key, cfg)
                else:
                    self.assertIn("--dmtp5", cfg["args"])
                    self.assertIn("--vision", cfg["args"])
                    for key in keys:
                        self.assertIn(key, cfg)


    def test_the_adopted_config_leaves_lookup_drafting_to_the_start(self):
        """adopt.plan knows no card (only its memory): it writes no LOOK key and no --spec; the start of the same launch writes the key by the card it runs on
        (LaunchDrafting.test_a_start_writes_the_lookup_key_by_the_card_it_runs_on)."""
        from strata_cli.launch import adopt
        for drafting in (None, "off", "on"):
            with self.subTest(drafting=drafting), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=True):
                folder = Install.prepare(Install(), Path(td), vision_file=False, dmtp5_file=True)
                cfg, problems = adopt.plan(family="nemochonk", model="Compact", model_dir=folder, data_dir=Path(td) / "data", src=Path(td), context=65536, kv=None,
                                           model_name="nemochonk-compact", family_def={}, log=Path(td) / "x.log", backend="hip", vram_gb=16.0, ram_gb=64.0, drafting=drafting)
                self.assertEqual(problems, [])
                self.assertNotIn(F.LOOK_CONFIG_KEY, cfg)
                self.assertNotIn("--spec", cfg["args"])
                self.assertEqual("--dmtp5" in cfg["args"], drafting == "on")


class Mcp(unittest.TestCase):
    """Strata's MCP server (tools/strata_mcp.py) tells an agent what an install does.  On the AMD Vulkan engine it says what setup does there: no pictures and a download with no
    Vision file; drafting by the engine's own default (on for the RX 7900 XTX, off for an RX 6900 XT) and the DMTP5 file on `mtp on`.  The HIP engine keeps both."""

    def server(self, td: str, card: dict | None = None):
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        import strata_mcp as M
        s = M.Strata(Path(td), ROOT)
        hw = {"ram_gb": 128.0, "disk_free_gb": 5000.0, "os": "Linux", "cpu": {"avx2": True, "name": "x"},
              "gpus": [card or {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "vram_gb": 24.0, "usable": True, "arch": "gfx1100"}]}
        return M, s, hw

    def test_the_fit_row_and_the_install_plan_follow_the_engine(self):
        for vulkan in (True, False):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                    mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all", "STRATA_DATA_DIR": td}):
                M, s, hw = self.server(td)
                row = s.nemochonk_fit_row("Compact", 128.0, s.engine_gpus(hw))
                self.assertEqual(row["vision"], not vulkan)
                self.assertEqual(row["drafting_words"], F.VULKAN_DRAFTING_WORDS if vulkan else None)
                if vulkan:
                    self.assertTrue(row["dmtp5"])                                                        # on by default on the RX 7900 XTX
                    self.assertFalse(row["elastic"])                                                     # AMD's rules: no CUDA-only elastic KV
                with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=5000.0):
                    plan, args = M.Tools(s).install_plan("nemochonk", "Compact", 65536, None, None, None, None, None, None, None, None, mtp="on")
                files = F.files_of("Compact", vision=not vulkan, dmtp5=True)
                self.assertEqual(plan["download_gb"], round(sum(F.size_of(n) / 1e9 for n in files), 1))
                self.assertEqual(plan["images"], "no" if vulkan else "yes")
                self.assertEqual(args[args.index("--vision") + 1], "no" if vulkan else "yes")

    def test_the_fit_row_of_an_rx_6900_xt_and_rx_9070_xt_says_lookup_drafting_is_on(self):
        """LOOK drafting alone by default on the RX 6900 XT class (no DMTP5 file in the download), DMTP-5 on the RX 9070 XT; an RX 7900 XT (not measured) stays off; the HIP engine says nothing of it."""
        for card, vulkan, look in (({"index": 0, "name": "AMD Radeon RX 6900 XT", "vendor": "amd", "vram_gb": 16.0, "usable": True, "arch": "gfx1030"}, True, True),
                                   ({"index": 0, "name": "AMD Radeon RX 9070 XT", "vendor": "amd", "vram_gb": 16.0, "usable": True, "arch": "gfx1201"}, True, False),
                                   ({"index": 0, "name": "AMD Radeon RX 7900 XT", "vendor": "amd", "vram_gb": 20.0, "usable": True, "arch": "gfx1100"}, True, False),
                                   ({"index": 0, "name": "AMD Radeon RX 9070 XT", "vendor": "amd", "vram_gb": 16.0, "usable": True, "arch": "gfx1201"}, False, False)):
            with self.subTest(card=card["name"], vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                    mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all", "STRATA_DATA_DIR": td}):
                M, s, hw = self.server(td, card)
                row = s.nemochonk_fit_row("Compact", 128.0, s.engine_gpus(hw))
                if not vulkan:
                    self.assertNotIn("look", row)
                    self.assertIsNone(row["drafting_words"])
                    continue
                dmtp5 = card["arch"] == "gfx1201"
                self.assertIs(bool(row["dmtp5"]), dmtp5)
                self.assertIs(row["look"], look)
                self.assertEqual(row["drafting_words"], F.VULKAN_LOOK_WORDS if look else F.VULKAN_DRAFTING_WORDS if dmtp5 else F.VULKAN_DRAFTING_OFF_WORDS)
                with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=5000.0):
                    plan, _args = M.Tools(s).install_plan("nemochonk", "Compact", 65536, None, None, None, None, None, None, None, None)
                self.assertEqual(plan["download_gb"], round(sum(F.size_of(n) / 1e9 for n in F.files_of("Compact", vision=False, dmtp5=False)), 1))     # no DMTP5 file


class BuildChoice(unittest.TestCase):
    """The build a computer gets when none is named (nemochonk_fit.recommend): its plan applies CUDA-only rules (elastic KV) unless a backend is given.  On the AMD Vulkan engine setup and
    `strata launch` judge by AMD's rules ("hip") and the Vulkan engine's drafting rule (vulkan=True); the HIP engine and the other makes keep the call they had."""

    def spy(self):
        from strata_control import nemochonk_fit
        real, seen = nemochonk_fit.plan, []

        def plan(*args, **kw):
            p = real(*args, **kw)
            seen.append((kw.get("backend", "cuda"), kw.get("vulkan", False), p["elastic"]))
            return p
        return mock.patch.object(nemochonk_fit, "plan", side_effect=plan), seen

    def launch(self, vulkan: bool):
        from strata_cli.launch import cmd as C
        gpus = [{"vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "usable": True}]
        hw = {"ram_gb": 64.0, "ram_available_gb": 60.0, "gpus": gpus, "mac": False}
        comp = mock.Mock(raw=hw, ram_gb=64.0, gpus=gpus, usable_gpus=gpus, main_vram_gb=24.0, engine_vendor="amd", other_vendor_note=None, new_card_note=None)
        cat = mock.Mock()
        cat.computer.return_value = comp
        cat.max_context.return_value = F.DEFAULT_CONTEXT
        cat.rows.return_value = []
        patch, seen = self.spy()
        with patch, mock.patch.object(F, "vulkan_engine", return_value=vulkan):
            C.apply_defaults(S.LaunchSettings(family="nemochonk"), cat)
        return seen

    def test_strata_launch_judges_the_vulkan_engine_by_amds_rules(self):
        self.assertEqual(self.launch(True)[0], ("hip", True, False))                                   # recommend's plan of Ultra
        self.assertEqual(self.launch(False)[0], ("cuda", False, True))                                 # the HIP engine: the call it had

    def test_strata_launch_plans_no_pictures_on_the_vulkan_engine(self):
        """The Vulkan engine reads no pictures, so setup plans none (install_nemochonk).  `strata launch` with the default pictures must choose the same build: on a 12 GB card with
        48 GB of RAM room held for a picture reader would move the choice from Ultra to Compact."""
        from strata_cli.launch import cmd as C
        gpus = [{"vendor": "amd", "name": "AMD Radeon RX 7700 XT", "vram_gb": 12.0, "usable": True}]
        hw = {"ram_gb": 48.0, "gpus": gpus, "mac": False}                                              # no free-RAM figure: the plan by the RAM alone, as setup's
        comp = mock.Mock(raw=hw, ram_gb=48.0, gpus=gpus, usable_gpus=gpus, main_vram_gb=12.0, engine_vendor="amd", other_vendor_note=None, new_card_note=None)
        cat = mock.Mock()
        cat.computer.return_value = comp
        cat.max_context.return_value = F.DEFAULT_CONTEXT
        cat.rows.return_value = []
        for vulkan, want in ((True, "Ultra"), (False, "Ultra")):                                      # (the HIP plan holds no room for its reader either)
            with self.subTest(vulkan=vulkan), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                s, _notes = C.apply_defaults(S.LaunchSettings(family="nemochonk"), cat)
                self.assertEqual(s.model, want)

    def test_setup_judges_the_vulkan_engine_by_amds_rules(self):
        for vulkan, want in ((True, ("hip", True, False)), (False, ("cuda", False, True))):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                home_dir = Path(td)
                folder = Install.prepare(Install(), home_dir, vision_file=False)
                with open(folder / F.MODEL_FILES["Ultra"], "wb") as f:                                 # either build may be chosen: both are here, nothing is fetched
                    sparse_sized(f, F.FILES[F.MODEL_FILES["Ultra"]][0])
                patch, seen = self.spy()
                a = ns(models_dir=str(home_dir / "models"), context=131072, vision="no", mtp="off")
                with patch, mock.patch.object(F, "gsqrco_released", return_value=False):          # the packs' plan (0.2.42 picks a GSQ-RCO GGUF on HIP / CUDA when nothing is named)
                    self.assertEqual(Install.run_install(Install(), a, home_dir, vulkan), 0)
                self.assertEqual(seen[0], want)                                                        # recommend's plan of Ultra

    def test_setup_judges_a_file_of_the_persons_own_by_amds_rules(self):
        """The person's own file that is not a pack of ours (the original safetensors folder): setup plans its memory with the build recommend picks, the second recommend call.
        It is judged by AMD's rules and the Vulkan engine's drafting rule there too."""
        class Planned(Exception):
            pass
        for vulkan, want in ((True, ("hip", True, False)), (False, ("cuda", False, True))):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                home_dir = Path(td)
                own = home_dir / "own"
                own.mkdir()
                for n in ("params.json", "tekken.json"):
                    (own / n).write_text("{}", encoding="utf-8")
                self.assertEqual(F.community_size(own), F.SAFETENSORS_SIZE)                            # a size of its own: the first recommend call is not made
                patch, seen = self.spy()
                a = ns(models_dir=str(home_dir / "models"), gguf_dir=str(own), context=131072, vision="no", mtp="off")
                with patch, mock.patch.object(strata_setup, "nemochonk_plan", side_effect=Planned), self.assertRaises(Planned):
                    Install.run_install(Install(), a, home_dir, vulkan)
                self.assertTrue(seen)
                self.assertEqual(set(seen), {want})                                                    # every plan recommend made


class Refresh(unittest.TestCase):
    """The stale-config refresh (state_epoch, setup.refresh_untouched_config) runs setup again with the words choices_from_config reads from the config.  A config written for the
    Vulkan engine has no DMTP5 key because the engine does not draft by default on that card (or came from before it drafted), not because the person said Off: the refresh says no
    --mtp word, so it does not save an Off."""

    def read(self, cfg: dict, vulkan: bool) -> dict:
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan):
            p = Path(td) / "strata-nemochonk-compact.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            return strata_setup.choices_from_config(p)

    def refresh_cmd(self, cfg: dict, vulkan: bool) -> list:
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                mock.patch.object(strata_setup.state_epoch, "needs_auto_refresh", return_value=True), \
                mock.patch.object(strata_setup.subprocess, "run", return_value=mock.Mock(returncode=1)) as run:
            p = Path(td) / "strata-nemochonk-compact.json"
            p.write_text(json.dumps(cfg), encoding="utf-8")
            strata_setup.refresh_untouched_config(p, cfg)
            return [str(x) for x in run.call_args.args[0]]

    def test_the_engines_limit_is_no_mtp_word(self):
        plain = {"arch": "nemochonk", "backend": "hip", "args": ["--model", "/m/" + F.MODEL_FILES["Compact"], "--ctx", "65536"], "port": 8080}
        self.assertIsNone(self.read(plain, vulkan=True)["mtp"])
        self.assertNotIn("--mtp", self.refresh_cmd(plain, vulkan=True))
        self.assertEqual(self.read({**plain, "mtp": False}, vulkan=True)["mtp"], "off")                 # the person's Off (the app's switch) is still theirs
        self.assertEqual(self.read(plain, vulkan=False)["mtp"], "off")                                 # the HIP engine: as before
        cmd = self.refresh_cmd(plain, vulkan=False)
        self.assertEqual(cmd[cmd.index("--mtp") + 1], "off")
        self.assertEqual(self.read({**plain, F.DMTP5_CONFIG_KEY: "/m/" + F.DMTP5_FILE}, vulkan=True)["mtp"], "on")


class LaunchDrafting(unittest.TestCase):
    XTX = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "usable": True, "vendor": "amd", "arch": "gfx1100"}
    RX6900 = {"index": 0, "name": "AMD Radeon RX 6900 XT", "vram_gb": 16.0, "usable": True, "vendor": "amd", "arch": "gfx1030"}
    RX9070 = {"index": 0, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "usable": True, "vendor": "amd", "arch": "gfx1201"}

    def test_the_default_is_on_only_where_it_was_measured_faster(self):
        """The Vulkan engine drafts on every card (`--mtp on`); with nothing said only on the RX 7900 XTX and the RX 9070 XT."""
        for card, vulkan, want in ((self.XTX, True, True), (self.RX6900, True, False), (self.RX9070, True, True), (self.RX9070, False, True), (self.RX6900, False, False)):
            with self.subTest(card=card["name"], vulkan=vulkan):
                runner = R.Runner.__new__(R.Runner)
                runner.s = S.LaunchSettings(family="nemochonk", model="Compact", vision="off")
                with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(R.Runner, "nemochonk_on_vulkan", return_value=vulkan), \
                        mock.patch.object(R.Runner, "_nemochonk_here", return_value=("hip", [card], False, 64.0)):
                    self.assertIs(runner.nemochonk_dmtp5_default({}), want)
                    self.assertIs(runner.nemochonk_drafts_here({}), vulkan or card is not self.RX6900)

    def test_lookup_drafting_is_the_default_on_the_rx_6900_xt(self):
        """The Vulkan engine drafts with LOOK alone by default on the RX 6900 XT class (the card this start runs on), never where DMTP-5 is the default (the XTX, the RX 9070 XT), never on an
        unmeasured card, never on the HIP engine."""
        rx7900xt = {"index": 0, "name": "AMD Radeon RX 7900 XT", "vram_gb": 20.0, "usable": True, "vendor": "amd", "arch": "gfx1100"}
        for card, vulkan, want in ((self.RX9070, True, False), (self.RX6900, True, True), (self.XTX, True, False), (rx7900xt, True, False), (self.RX9070, False, False),
                                   (self.RX6900, False, False)):
            with self.subTest(card=card["name"], vulkan=vulkan):
                runner = R.Runner.__new__(R.Runner)
                runner.s = S.LaunchSettings(family="nemochonk", model="Compact", vision="off")
                with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(R.Runner, "nemochonk_on_vulkan", return_value=vulkan), \
                        mock.patch.object(R.Runner, "_nemochonk_here", return_value=("hip", [card], False, 64.0)):
                    self.assertIs(runner.nemochonk_look_default({}), want)

    def plan_line(self, mtp, vulkan: bool, drafts: bool = False, default: bool = False, look: bool = False) -> str:
        runner = R.Runner.__new__(R.Runner)
        runner.s = S.LaunchSettings(family="nemochonk", model="Compact", mtp=mtp)
        with mock.patch.object(R.Runner, "is_qwen4", return_value=False), mock.patch.object(R.Runner, "is_ling32", return_value=False), \
                mock.patch.object(R.Runner, "is_nemochonk", return_value=True), mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), \
                mock.patch.object(R.Runner, "nemochonk_on_vulkan", return_value=vulkan), mock.patch.object(R.Runner, "nemochonk_dmtp5_default", return_value=default), \
                mock.patch.object(R.Runner, "nemochonk_drafts_here", return_value=drafts), mock.patch.object(R.Runner, "nemochonk_look_default", return_value=look):
            return runner.drafting_plan_line()

    def test_the_plan_line_says_lookup_drafting(self):
        look = "Drafting: lookup (on by default on this card; no download; --mtp on adds DMTP-5, a 1 GiB download; --mtp off turns it off)"
        self.assertEqual(self.plan_line(None, vulkan=True, drafts=True, look=True), look)
        self.assertEqual(self.plan_line("on", vulkan=True, drafts=True, look=True), "Drafting: DMTP5 (on; downloads a 1 GiB file)")
        self.assertEqual(self.plan_line("off", vulkan=True, drafts=True, look=True), "Drafting: off (--mtp on turns it on)")

    def test_the_plan_line_on_the_vulkan_engine(self):
        """On a card where it is off by default the plan names the engine and how to turn it on, never "this graphics card does not draft"."""
        line = self.plan_line(None, vulkan=True, drafts=True)
        self.assertEqual(line, f"Drafting: off - {F.VULKAN_DRAFTING_OFF_WORDS}")
        self.assertNotIn("graphics card", line)
        self.assertEqual(self.plan_line(None, vulkan=True, drafts=True, default=True), "Drafting: DMTP5 (on by default on this card; downloads a 1 GiB file; --mtp off turns it off)")
        self.assertEqual(self.plan_line("on", vulkan=True, drafts=True), "Drafting: DMTP5 (on; downloads a 1 GiB file)")
        self.assertEqual(self.plan_line("off", vulkan=True, drafts=True, default=True), "Drafting: off (--mtp on turns it on)")

    def test_the_hip_engine_keeps_the_card_words(self):
        self.assertEqual(self.plan_line("on", vulkan=False), F.DRAFT_NOT_ON_THIS_CARD_WORDS)
        self.assertEqual(self.plan_line(None, vulkan=False), "Drafting: off (this card does not draft with DMTP-5)")
        self.assertEqual(self.plan_line("on", vulkan=False, drafts=True), "Drafting: DMTP5 (on; downloads a 1 GiB file)")

    def start(self, h, vulkan: bool, card: dict, mtp, extra: dict | None = None):
        from tests.terminal.launch_support import HW_12, catalog
        hw = {**HW_12, "gpus": [card]}
        folder = h.base / "m"
        folder.mkdir(exist_ok=True)
        (folder / F.MODEL_FILES["Compact"]).write_bytes(b"x")
        with open(folder / F.DMTP5_FILE, "wb") as f:                                                   # at its pinned size (nemochonk_family.companion_of)
            sparse_sized(f, F.FILES[F.DMTP5_FILE][0])
        installed = h.base / "strata-nemochonk-compact.json"
        installed.write_text(json.dumps({"exe": "component:" + F.COMPONENT, "arch": F.ARCH, "backend": "hip", "family": F.FAMILY, "port": 8080,
                                         "args": ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"], **(extra or {})}), encoding="utf-8")
        s = S.LaunchSettings(family="nemochonk", model="Compact", name="vk", mtp=mtp, vision="off")
        seen = []
        with mock.patch.object(F, "vulkan_engine", return_value=vulkan), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            r = R.Runner(s, catalog=catalog(hw), emit=seen.append)
            cfg = json.loads(r.build_config(installed).read_text(encoding="utf-8"))
            notes = S.check_nemochonk(s, vram_gb=card["vram_gb"], ram_gb=64.0, vendor="amd", cards=hw["gpus"])
        return cfg, [e.text for e in seen if "draft" in e.text.lower()], notes, folder

    def test_mtp_on_drafts_on_the_vulkan_engine_on_any_card(self):
        """A start with `--mtp on` (Runner.build_config) on the Vulkan engine takes the DMTP5 shard beside the pack, also on an RX 6900 XT, and says nothing against it.  The HIP engine on an
        RX 6900 XT (no DMTP-5 there) refuses it in one line, as before."""
        from tests.terminal.launch_support import Home
        for card in (self.XTX, self.RX6900):
            with self.subTest(card=card["name"]), Home() as h:
                cfg, said, notes, folder = self.start(h, True, card, "on")
                self.assertEqual(cfg["args"][cfg["args"].index("--dmtp5") + 1], str(folder / F.DMTP5_FILE))
                self.assertEqual(said, [])
                self.assertFalse([n for n in notes if "draft" in n.text.lower()])
        with Home() as h:
            cfg, said, notes, _ = self.start(h, False, self.RX6900, "on")
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertEqual(said, [F.DRAFT_NOT_ON_THIS_CARD_WORDS])
            self.assertFalse([n for n in notes if "draft" in n.text.lower()])                       # not said a second time

    def test_a_start_writes_the_lookup_key_by_the_card_it_runs_on(self):
        """`strata launch` (Runner.build_config) on the Vulkan engine: the LOOK key follows the card of this start, also for a pack set up before LOOK was a default (no key).  `--mtp off`,
        an earlier Off with nothing said now, and the DMTP5 shard (`--mtp on`) leave it out; the RX 7900 XTX and the HIP engine never get it."""
        from tests.terminal.launch_support import Home
        rx9070 = {**self.RX9070, "name": "AMD Radeon RX 9070 series / AI PRO R9700 (gfx1201)", "vram_gb": 15.98}          # setup's name with no product name (Linux)
        for card, vulkan, mtp, extra, want in ((self.RX6900, True, None, None, True), (rx9070, True, None, None, False), (self.RX6900, True, "off", None, False),
                                               (self.RX6900, True, None, {"mtp": False}, False), (self.RX6900, True, "on", None, False), (self.XTX, True, None, None, False),
                                               (self.RX6900, True, None, {F.LOOK_CONFIG_KEY: True}, True), (self.XTX, True, None, {F.LOOK_CONFIG_KEY: True}, False),
                                               (self.RX6900, True, "off", {F.LOOK_CONFIG_KEY: True}, False), (rx9070, False, None, None, False)):
            with self.subTest(card=card["name"], vulkan=vulkan, mtp=mtp, extra=extra), Home() as h:
                cfg, said, _notes, _ = self.start(h, vulkan, card, mtp, extra)
                self.assertIs(cfg.get(F.LOOK_CONFIG_KEY), True if want else None)
                self.assertNotIn("--spec", cfg["args"])
                self.assertEqual("--dmtp5" in cfg["args"], mtp == "on")
                self.assertEqual(cfg.get(F.VULKAN_DRAFTING_SAID_KEY), mtp if vulkan else None)       # the person's word on the Vulkan engine only

    def test_a_pack_set_up_before_the_engine_drafted_says_so_on_the_xtx(self):
        """A pack set up with the Vulkan engine before it drafted (no DMTP5 key) starts plain on the RX 7900 XTX and says the one "set up before drafting was on" line; an RX 6900 XT
        says nothing."""
        from tests.terminal.launch_support import Home
        for card, want in ((self.XTX, [F.DRAFT_NOT_DOWNLOADED_WORDS]), (self.RX6900, [])):
            with self.subTest(card=card["name"]), Home() as h:
                cfg, said, _notes, _ = self.start(h, True, card, None)
                self.assertNotIn("--dmtp5", cfg["args"])
                self.assertEqual(said, want)


class NoticesDrafting(unittest.TestCase):
    def notices(self, mtp, vulkan: bool):
        from strata_control import nemochonk_fit
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="off", mtp=mtp)
        real = nemochonk_fit.plan
        seen = []

        def spy(*args, **kw):
            seen.append((kw.get("dmtp5"), kw.get("vulkan", False)))
            return real(*args, **kw)
        with mock.patch.object(F, "vulkan_engine", return_value=vulkan), mock.patch.object(nemochonk_fit, "plan", side_effect=spy), \
                mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=16.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 16.0}]))
        return text, seen

    def test_the_plan_takes_the_persons_word_by_the_vulkan_engines_rule(self):
        """The fit notices plan with the person's word and the Vulkan engine's rule (vulkan=True); drafting is said by the Runner's plan line only, never in a notice."""
        for mtp in ("on", None):
            with self.subTest(mtp=mtp):
                text, seen = self.notices(mtp, vulkan=True)
                self.assertNotIn("Vulkan", text)
                self.assertNotIn("draft", text.lower())
                self.assertEqual(seen, [(mtp, True)])

    def test_the_hip_engine_plans_the_persons_word(self):
        for mtp in ("on", None):
            with self.subTest(mtp=mtp):
                text, seen = self.notices(mtp, vulkan=False)
                self.assertNotIn("Vulkan", text)
                self.assertEqual(seen, [(mtp, False)])


class GsqBuilds(unittest.TestCase):
    """The GSQ-RCO GGUF builds (0.2.40, nemochonk_family.GSQRCO_BUILDS) on the AMD Vulkan engine: it reads only the .strata packs (Ultra, Compact), so they are never offered there, and a person
    who names one gets one plain line (VULKAN_GSQ_WORDS) from setup, `strata launch`, the server's start and the app, not an engine that stops at the file.  Other engines: unchanged."""

    GSQ = "/m/" + F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"]
    RX7900XTX = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 24.0}

    def test_the_words(self):
        self.assertEqual(F.VULKAN_GSQ_WORDS, "the AMD Vulkan engine reads the .strata builds (Ultra, Compact); the GSQ-RCO GGUF builds need the HIP engine")
        app = ROOT.parent / "app" / "host" / "server" / "nemochonk.mjs"
        if app.is_file():
            self.assertIn(f"export const NEMOCHONK_VULKAN_GSQ_WORDS = '{F.VULKAN_GSQ_WORDS}';", app.read_text(encoding="utf-8"))

    def test_not_offered_on_the_vulkan_engine(self):
        show = {F.GSQRCO_SHOW_ENV: "1"}
        self.assertEqual(F.offered_builds(env=show, vulkan=True), F.BUILDS)
        self.assertEqual(F.offered_builds(env=show, vulkan=False), F.ALL_BUILDS)
        self.assertEqual(F.offered_builds(env={}, vulkan=False), F.ALL_BUILDS if F.gsqrco_released() else F.BUILDS)     # (shown by default since 0.2.42)
        self.assertEqual(F.offered_builds(env={}, vulkan=True), F.BUILDS)
        for vulkan, want in ((True, F.BUILDS), (False, F.ALL_BUILDS)):
            with self.subTest(vulkan=vulkan), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                self.assertEqual(F.offered_builds(env=show), want)                       # the engine installed here decides when nothing is said

    def test_the_refusal(self):
        for named in (*F.GSQRCO_BUILDS, self.GSQ):
            self.assertEqual(F.vulkan_gsq_refusal(named, vulkan=True), F.VULKAN_GSQ_WORDS, named)
            self.assertIsNone(F.vulkan_gsq_refusal(named, vulkan=False), named)
        for named in ("Ultra", "Compact", "/m/" + F.MODEL_FILES["Compact"], "/m/NemoChonk-Nano-95B-A7B-UD-Q4_K_XL.gguf", None, ""):
            self.assertIsNone(F.vulkan_gsq_refusal(named, vulkan=True), named)

    def test_never_recommended_on_the_vulkan_engine(self):
        from strata_control import nemochonk_fit as N
        self.assertIn(N.recommend([24.0], 32.0, include_gsqrco=True), F.GSQRCO_BUILDS)                # the HIP / CUDA rule: a GSQ-RCO build
        got = N.recommend([24.0], 32.0, include_gsqrco=True, backend="hip", vulkan=True, card=self.RX7900XTX)
        self.assertIn(got, F.BUILDS)
        self.assertEqual(got, N.recommend([24.0], 32.0, backend="hip", vulkan=True, card=self.RX7900XTX))

    def test_build_run_config_refuses_on_the_vulkan_engine(self):
        with tempfile.TemporaryDirectory() as td:
            vk, hip = Path(td) / "vk", Path(td) / "hip"
            for folder, backend in ((vk, "vulkan"), (hip, "hip")):
                folder.mkdir()
                (folder / F.EXE).write_bytes(b"x")
                (folder / "engine-component.json").write_text(json.dumps({"backend": backend}), encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                F.build_run_config(self.GSQ, vk / F.EXE, [self.RX7900XTX], 64.0)
            self.assertIn(F.VULKAN_GSQ_WORDS, str(cm.exception))
            cfg = F.build_run_config(self.GSQ, hip / F.EXE, [self.RX7900XTX], 64.0)                   # the HIP engine: as before
            self.assertEqual(cfg["args"][:2], ["--model", str(Path(self.GSQ))])
            cfg = F.build_run_config("/m/" + F.MODEL_FILES["Compact"], vk / F.EXE, [self.RX7900XTX], 64.0)     # a pack on the Vulkan engine: as before
            self.assertEqual(cfg["args"][1], str(Path("/m/" + F.MODEL_FILES["Compact"])))

    def setup_words(self, vulkan: bool, **kw) -> str:
        """What setup says when it stops (install_nemochonk with the Install harness)."""
        import contextlib
        import io
        out = io.StringIO()
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}), contextlib.redirect_stdout(out):
            home_dir = Path(td)
            Install.prepare(Install(), home_dir, vision_file=False)
            if kw.get("gguf_dir") == "GSQ":
                own = home_dir / "own"
                own.mkdir()
                with open(own / F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"], "wb") as f:
                    sparse_sized(f, F.GSQRCO_FILES[F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"]][0])
                kw["gguf_dir"] = str(own / F.GSQRCO_MODEL_FILES["GSQ-RCO-IQ3_S"])
            a = ns(models_dir=str(home_dir / "models"), context=65536, vision="no", mtp="off", **kw)
            with mock.patch.object(strata_setup, "say", side_effect=lambda *x, **k: print(*x)), self.assertRaises(SystemExit):
                Install.run_install(Install(), a, home_dir, vulkan)
        return out.getvalue()

    def test_setup_refuses_a_named_build_in_words(self):
        self.assertIn(F.VULKAN_GSQ_WORDS, self.setup_words(True, model="GSQ-RCO-IQ3_S"))           # (the HIP engine installs it since 0.2.42: test_the_refusal)

    def test_setup_refuses_a_file_of_the_persons_own_in_words(self):
        self.assertIn(F.VULKAN_GSQ_WORDS, self.setup_words(True, gguf_dir="GSQ"))                     # (the HIP engine runs it since 0.2.42: test_the_refusal)

    def test_strata_launch_refuses_in_words(self):
        gpus = [{"vendor": "amd", "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "usable": True}]
        for vulkan in (True, False):
            for kw in ({"model": "GSQ-RCO-IQ3_S"}, {"model_path": self.GSQ}):
                with self.subTest(vulkan=vulkan, **kw), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                    notes = S.check_nemochonk(S.LaunchSettings(family="nemochonk", **kw), vram_gb=24.0, ram_gb=64.0, vendor="amd", cards=gpus)
                    errors = [n for n in notes if n.level == "error"]
                    self.assertEqual(len(errors), 1 if vulkan else 0)
                    if vulkan:
                        self.assertIn(F.VULKAN_GSQ_WORDS, errors[0].text)
                        self.assertIn("GSQ-RCO-IQ3_S", errors[0].text)
        with mock.patch.object(F, "vulkan_engine", return_value=True):
            notes = S.check_nemochonk(S.LaunchSettings(family="nemochonk", model="Compact"), vram_gb=24.0, ram_gb=64.0, vendor="amd", cards=gpus)
            self.assertEqual([n for n in notes if n.level == "error"], [])                             # a pack on the Vulkan engine: as before
            notes = S.check_nemochonk(S.LaunchSettings(family="nemochonk", model="GSQ-RCO-IQ3_S"), vram_gb=24.0, ram_gb=64.0, vendor="nvidia", cards=[])
            self.assertEqual([n for n in notes if n.level == "error"], [])                             # an NVIDIA PC never runs the AMD Vulkan engine

    def test_the_server_start_refuses_in_words(self):
        from serve import nemochonk_kind as K
        with tempfile.TemporaryDirectory() as td:
            exes = {}
            for backend in ("vulkan", "hip"):
                folder = Path(td) / backend
                folder.mkdir()
                (folder / F.EXE).write_bytes(b"x")
                (folder / "engine-component.json").write_text(json.dumps({"backend": backend}), encoding="utf-8")
                exes[backend] = str(folder / F.EXE)
            cfg = {"arch": "nemochonk", "backend": "hip", "args": ["--model", self.GSQ, "--ctx", "65536"]}
            with self.assertRaises(SystemExit) as cm:
                K.engine_args(dict(cfg), exes["vulkan"], announce=False)
            self.assertIn(F.VULKAN_GSQ_WORDS, str(cm.exception))
            with mock.patch.object(K, "memory_args", side_effect=lambda a, *x, **k: a):
                self.assertEqual(K.engine_args(dict(cfg), exes["hip"], announce=False)[:2], ["--model", self.GSQ])     # the HIP engine: the start as before
                pack = {**cfg, "args": ["--model", "/m/" + F.MODEL_FILES["Compact"], "--ctx", "65536"]}
                self.assertEqual(K.engine_args(dict(pack), exes["vulkan"], announce=False)[:2], ["--model", "/m/" + F.MODEL_FILES["Compact"]])


if __name__ == "__main__":
    unittest.main()
