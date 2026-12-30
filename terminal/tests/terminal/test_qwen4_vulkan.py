"""Qwen4-35B-A3B on the AMD Vulkan engine (engine/vulkan, a q4_lite build added with `strata components add-build`): the GGUF builds only (it has no .strata reader), and
DFlash2 as Auto at its measured window per card class (drafting.QWEN4_VULKAN_DF2_CLASSES).  The HIP engine's rules are unchanged: Auto the MTP, DFlash2 by name at its own windows."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import drafting
from strata_control import qwen4_family as F

GGUF = "qwen4-35b-a3b-ud-q4_k_xl"
MARKS = b"\0" * 64 + b"unsupported DF2P geometry (check attention heads, 512-wide GEMM tiles, convolution)\0--draft-tap\0selector codebooks: Q4_0 rows\0--mtp-draft-vocab FILE (or --mtp DIR\0--draft-fallback" + b"\0" * 64


def engine_folder(root: Path, backend: str) -> Path:
    """A q4_lite engine program in a folder whose manifest names its family (what add-build writes)."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "strata").write_bytes(MARKS)
    (root / "engine-component.json").write_text(json.dumps({"backend": backend}), encoding="utf-8")
    return root / "strata"


class Windows(unittest.TestCase):
    def test_the_vulkan_window_per_card_class(self):
        self.assertEqual(drafting.qwen4_vulkan_df2_window(["gfx1201"]), 6)
        self.assertEqual(drafting.qwen4_vulkan_df2_window(["gfx1200"]), 6)
        for a in ("gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1030", "gfx1031", "gfx1032"):
            self.assertEqual(drafting.qwen4_vulkan_df2_window([a]), 8, a)
        self.assertEqual(drafting.qwen4_vulkan_df2_window(["gfx1201", "gfx1100"]), 6)              # several cards: the narrowest
        self.assertEqual(drafting.qwen4_vulkan_df2_window(["gfx1036", "gfx1100"]), 8)              # an iGPU beside the card does not count
        for archs in (["gfx906"], ["gfx1100", "gfx906"], [], None):
            self.assertIsNone(drafting.qwen4_vulkan_df2_window(archs), archs)

    def test_window_for_follows_the_engine_family(self):
        with tempfile.TemporaryDirectory() as td:
            vk = engine_folder(Path(td) / "vk", "vulkan")
            hip = engine_folder(Path(td) / "hip", "hip")
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1201"], engine=vk), 6)
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1100"], engine=vk), 8)
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1031"], engine=vk), 8)
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1201"], engine=hip), 6)          # the HIP engine: its own windows, as before
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1100"], engine=hip), 5)
            self.assertEqual(drafting.qwen4_window_for("hip", ["gfx1100"]), 5)
            self.assertEqual(drafting.qwen4_window_for("cuda", ["sm_86"], engine=vk), drafting.QWEN4_GGUF_WINDOW)


class Auto(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.vk = engine_folder(Path(self.td.name) / "vk", "vulkan")
        self.hip = engine_folder(Path(self.td.name) / "hip", "hip")
        patcher = mock.patch.object(drafting, "qwen4_auto_plain", return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_auto_is_dflash2_on_the_vulkan_engine_and_the_mtp_on_hip(self):
        for a in ("gfx1201", "gfx1100", "gfx1031"):
            self.assertEqual(drafting.choice_of("auto", model_name=GGUF, backend="hip", archs=[a], engine=self.vk), "dflash2", a)
            self.assertEqual(drafting.choice_of("auto", model_name=GGUF, backend="hip", archs=[a], engine=self.hip), "mtp", a)
        self.assertEqual(drafting.choice_of("auto", model_name=GGUF, backend="hip", archs=["gfx906"], engine=self.vk), "mtp")      # a card of no class
        self.assertEqual(drafting.choice_of("mtp", model_name=GGUF, backend="hip", archs=["gfx1100"], engine=self.vk), "mtp")      # a named MTP stays the MTP
        self.assertEqual(drafting.choice_of("off", model_name=GGUF, backend="hip", archs=["gfx1100"], engine=self.vk), "off")

    def test_without_an_engine_the_installed_one_decides(self):
        with mock.patch.object(F, "vulkan_engine", return_value=True), mock.patch.object(drafting, "installed_qwen4_engine_exe", return_value=self.vk):
            self.assertTrue(drafting.qwen4_vulkan_auto("hip", ["gfx1100"]))
            self.assertEqual(drafting.choice_of("auto", model_name=GGUF, backend="hip", archs=["gfx1100"]), "dflash2")
        with mock.patch.object(F, "vulkan_engine", return_value=False):
            self.assertFalse(drafting.qwen4_vulkan_auto("hip", ["gfx1100"]))
            self.assertEqual(drafting.choice_of("auto", model_name=GGUF, backend="hip", archs=["gfx1100"]), "mtp")
        self.assertFalse(drafting.qwen4_vulkan_auto("cuda", ["sm_86"], self.vk))

    def test_decide_auto_without_the_drafter_file_is_the_mtp_without_a_note(self):
        with tempfile.TemporaryDirectory() as data:
            d = drafting.decide("auto", model_name=GGUF, backend="hip", archs=["gfx1100"], data_dir=data, mtp_here=True, engine=self.vk)
            self.assertEqual((d.drafter, d.note), ("mtp", ""))
            with mock.patch.object(drafting, "qwen4_pack_ready", return_value=True):
                d = drafting.decide("auto", model_name=GGUF, backend="hip", archs=["gfx1100"], data_dir=data, mtp_here=True, engine=self.vk)
                self.assertEqual((d.asked, d.drafter), ("auto", "dflash2"))
                self.assertIn("block-input", d.flags)
                d = drafting.decide("auto", model_name=GGUF, backend="hip", archs=["gfx1100"], data_dir=data, mtp_here=True, engine=self.vk, blocked=True)
                self.assertEqual((d.drafter, d.note), ("mtp", ""))                                   # several requests at once: the MTP, as Auto is elsewhere

    def cfg(self, data: Path) -> dict:
        return {"model_name": GGUF, "drafting": "auto", "backend": "hip",
                "args": ["--native", str(data / "trunk40.gguf"), "--mtp", str(data / "mtp-rt"), "--spec", "3", "--spec-min-p", "0.5"]}

    def test_apply_auto_starts_dflash2_at_the_card_window(self):
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            (data / "dflash2").mkdir()
            (data / "dflash2" / drafting.VOCAB_NAME).write_bytes(b"v")
            with mock.patch.object(drafting, "qwen4_pack_ready", return_value=True), mock.patch.object(drafting, "converted_ok", return_value=True):
                for archs, window in ((["gfx1201"], "6"), (["gfx1100"], "8"), (["gfx1031"], "8")):
                    cfg = self.cfg(data)
                    d = drafting.apply(cfg, data_dir=data, backend="hip", archs=archs, engine=self.vk)
                    self.assertEqual((d.asked, d.drafter), ("auto", "dflash2"), archs)
                    args = cfg["args"]
                    self.assertNotIn("--mtp", args)
                    self.assertEqual(args[args.index("--draft") + 1], "dflash2")
                    self.assertEqual(args[args.index("--spec") + 1], window, archs)
                    self.assertEqual(args.count("--spec"), 1)
                    self.assertEqual(args[args.index("--draft-tap") + 1], "block-input")
                cfg = self.cfg(data)
                d = drafting.apply(cfg, data_dir=data, backend="hip", archs=["gfx1100"], engine=self.hip)
                self.assertEqual(d.drafter, "mtp")                                                     # the HIP engine: Auto stays the MTP
                self.assertNotIn("--draft", cfg["args"])
            cfg = self.cfg(data)
            with mock.patch.object(drafting, "qwen4_pack_ready", return_value=False):
                d = drafting.apply(cfg, data_dir=data, backend="hip", archs=["gfx1100"], engine=self.vk)
            self.assertEqual((d.drafter, d.note), ("mtp", ""))                                         # no drafter file yet: the MTP, quietly (a start never downloads)
            self.assertIn("--mtp", cfg["args"])

    def test_request_slots_keep_the_mtp_on_the_vulkan_engine(self):
        """The Vulkan engine has no drafter per request (generate.cpp batch_df2_wanted is off there, drafting.NO_SLOT_DRAFTERS): with several requests at once Auto is the MTP
        without a note, and DFlash2 named is the MTP with the usual reason.  The run config says "hip"; the engine's folder says "vulkan".  The HIP engine is unchanged."""
        with tempfile.TemporaryDirectory() as td:
            data = Path(td)
            (data / "dflash2").mkdir()
            (data / "dflash2" / drafting.VOCAB_NAME).write_bytes(b"v")
            (data / "mtp-rt").mkdir()
            (data / "mtp-rt" / "experts.bin").write_bytes(b"x")                                     # the MTP layer is here
            with mock.patch.object(drafting, "qwen4_pack_ready", return_value=True), mock.patch.object(drafting, "converted_ok", return_value=True):
                cfg = self.cfg(data)
                d = drafting.apply(cfg, data_dir=data, backend="hip", archs=["gfx1100"], engine=self.vk, slots=4)
                self.assertEqual((d.asked, d.drafter, d.note), ("auto", "mtp", ""))
                self.assertNotIn("--draft", cfg["args"])
                cfg = {**self.cfg(data), "drafting": "dflash2"}
                d = drafting.apply(cfg, data_dir=data, backend="hip", archs=["gfx1100"], engine=self.vk, slots=4)
                self.assertEqual((d.asked, d.drafter, d.note), ("dflash2", "mtp", drafting.NOT_HERE))
                self.assertNotIn("--draft", cfg["args"])
                cfg = {**self.cfg(data), "drafting": "dflash2"}
                d = drafting.apply(cfg, data_dir=data, backend="hip", archs=["gfx1100"], engine=self.hip, slots=4)
                self.assertEqual((d.drafter, d.note), ("dflash2", ""))                                 # the HIP engine: DFlash2 named runs a drafter per request, as before
                d = drafting.apply(self.cfg(data), data_dir=data, backend="hip", archs=["gfx1100"], engine=self.hip, slots=4)
                self.assertEqual((d.drafter, d.note), ("mtp", ""))


class Builds(unittest.TestCase):
    def test_the_vulkan_engine_is_offered_the_gguf_builds_only(self):
        with mock.patch.object(F, "vulkan_engine", return_value=True), mock.patch.object(F, "vulkan_engine_reads_strata", return_value=False):
            offered = F.offered_builds("hip")
            self.assertFalse(set(offered) & set(F.BUILDS))
            self.assertEqual(offered[0], F.GGUF_BUILD)
            self.assertEqual(F.default_build_for("hip"), F.GGUF_BUILD)
        with mock.patch.object(F, "vulkan_engine", return_value=False):
            self.assertTrue(set(F.offered_builds("hip")) & set(F.BUILDS))                            # the HIP engine: the tiers, as before

    def test_a_vulkan_engine_that_reads_strata_is_offered_the_tiers(self):
        """A Vulkan build with the Q4S route (add-build recorded "reads_strata") is offered what the HIP engine is: the tiers first, Compact the default."""
        with mock.patch.object(F, "vulkan_engine", return_value=False):
            hip = F.offered_builds("hip"), F.default_build_for("hip")
        with mock.patch.object(F, "vulkan_engine", return_value=True), mock.patch.object(F, "vulkan_engine_reads_strata", return_value=True):
            self.assertEqual((F.offered_builds("hip"), F.default_build_for("hip")), hip)

    def test_vulkan_engine_reads_the_package_a_start_resolves(self):
        from strata_control import engine_component as ec, shape_engine
        with tempfile.TemporaryDirectory() as td:
            comps = Path(td)
            self.assertFalse(F.vulkan_engine(comps))
            engines = shape_engine.root(F.SHAPE, comps) / "engine"

            def package(name: str, backend: str, local: bool) -> None:
                folder = engines / name
                folder.mkdir(parents=True)
                (folder / "strata").write_bytes(b"x")
                (folder / ec.MANIFEST).write_text(json.dumps({
                    "schema_version": 2, "id": F.COMPONENT, "name": F.COMPONENT, "shape": F.SHAPE, "version": name.split("-")[0], "platform": ec.host_platform(),
                    "backend": backend, "archs": ["gfx1100"], "min_driver": {}, "build_id": "t", "min_runtime": None, "entrypoint": "strata",
                    "files": [{"path": "strata", "sha256": "0" * 64, "bytes": 1}], "signature": None, "local": local}), encoding="utf-8")

            package("0.1.83-vk-local", "vulkan", True)
            self.assertFalse(F.vulkan_engine(comps))                                                   # a local build nobody chose is not used
            (shape_engine.root(F.SHAPE, comps) / ".updates").mkdir(parents=True)
            (shape_engine.root(F.SHAPE, comps) / ec.UPDATE_STATE).write_text(json.dumps({"engine": {"pinned": "0.1.83-vk-local"}}), encoding="utf-8")
            self.assertTrue(F.vulkan_engine(comps))                                                    # chosen (add-build pins it)
            package("0.1.84-hip", "hip", False)
            self.assertTrue(F.vulkan_engine(comps))                                                    # the pin wins over a newer released engine
            (shape_engine.root(F.SHAPE, comps) / ec.UPDATE_STATE).write_text(json.dumps({"engine": {}}), encoding="utf-8")
            self.assertFalse(F.vulkan_engine(comps))                                                   # `use newest`: the released HIP engine
            self.assertFalse(F.vulkan_engine_reads_strata(comps))                                      # ... which is no Vulkan engine
            (shape_engine.root(F.SHAPE, comps) / ec.UPDATE_STATE).write_text(json.dumps({"engine": {"pinned": "0.1.83-vk-local"}}), encoding="utf-8")
            self.assertFalse(F.vulkan_engine_reads_strata(comps))                                      # a Vulkan build that did not say it reads them


class Loop(unittest.TestCase):
    """The Vulkan engine links loop_adapter_stub.cpp, which refuses --loop-adapter: `--loop on` must not reach it.  loop_ready is False there, the note names the engine, and the
    launcher does not send the person back to setup for the Loop file.  The HIP engine keeps its Loop (LOOP_READY ("gguf", "hip"))."""

    def test_no_loop_on_the_vulkan_engine_and_hip_keeps_it(self):
        from strata_cli.launch import runner as R, settings as S
        cfg = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": GGUF, "backend": "hip",
               "args": ["--native", "/m/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"]}
        s = S.LaunchSettings(family=F.FAMILY, model=F.GGUF_BUILD, loop="on")
        with mock.patch.object(F, "vulkan_engine", return_value=True):
            for build in (F.GGUF_BUILD, "Compact"):
                self.assertFalse(F.loop_ready(build, "hip"), build)
            self.assertEqual(F.loop_coming_note(F.GGUF_BUILD, "hip"), F.VULKAN_NO_LOOP_WORDS)
            with mock.patch.object(F, "build_of_config", return_value=F.GGUF_BUILD), mock.patch.object(F, "find_file", return_value=None):
                self.assertFalse(R.qwen4_loop_adapter_missing(cfg, s))
        with mock.patch.object(F, "vulkan_engine", return_value=False):
            self.assertTrue(F.loop_ready(F.GGUF_BUILD, "hip"))
            self.assertNotEqual(F.loop_coming_note(F.GGUF_BUILD, "hip"), F.VULKAN_NO_LOOP_WORDS)
            with mock.patch.object(F, "build_of_config", return_value=F.GGUF_BUILD), mock.patch.object(F, "find_file", return_value=None):
                self.assertTrue(R.qwen4_loop_adapter_missing(cfg, s))                               # the HIP engine: setup fetches the Loop file
        with mock.patch.object(F, "vulkan_engine", side_effect=AssertionError("not asked off AMD")):
            self.assertTrue(F.loop_ready(F.GGUF_BUILD, "cuda"))


class PictureReader(unittest.TestCase):
    """The main route's picture reader on the Vulkan engine is strata-vision-vulkan (the folder's GPU reader).  A start keeps it on the card; a section written for the processor
    gets the CPU program `strata-vision` beside it, never the Vulkan reader in CPU mode."""
    MP = {"pack": Path("/m/main/compact/pack"), "gguf": Path("/m/main/compact/Compact.gguf"), "mmproj": Path("/m/main/compact/vision/mmproj.gguf")}

    def test_the_vulkan_reader_stays_on_the_card_and_its_cpu_twin_is_strata_vision(self):
        from serve import qwen4_kind as K
        reader = "/c/engine/0.1.85-vk-local/strata-vision-vulkan"
        gpu = F.main_vision_section(reader, self.MP, 1024, gpu=True, cpu_exe="/c/engine/0.1.85-vk-local/strata-vision")
        cfg = {"exe": "component:strata-q4-lite", "arch": K.ARCH, "model_name": "qwen4-35b-a3b-compact", "backend": "hip", "vision": gpu,
               "args": ["--pack", "/m/main/compact/pack", "--native", "/m/main/compact/Compact.gguf", "--native-dense-gguf", "/m/main/compact/Compact.gguf", "--kv-grow", "--vision"]}
        self.assertTrue(F.is_main_converted_config(cfg, cfg["args"]))
        self.assertIs(K.amd_main_cpu_reader(cfg), cfg)
        cpu = F.main_vision_section(reader, self.MP, 1024, gpu=False)
        self.assertEqual((cpu["exe"], cpu["gpu"]), ("/c/engine/0.1.85-vk-local/strata-vision", False))


class PictureReaderDefault(unittest.TestCase):
    def test_a_card_under_23_gb_reads_pictures_on_the_processor(self):
        """The Vulkan engine's GPU reader stays on the card between pictures; the HIP engine's gives its memory back after each one."""
        for vulkan, small in ((True, "cpu"), (False, "gpu")):
            with self.subTest(vulkan=vulkan), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                self.assertEqual(F.main_reader_kind("hip", vram_gb=16.0), small)
                self.assertEqual(F.main_reader_kind("hip", vram_gb=24.0), "gpu")
                self.assertEqual(F.main_reader_kind("cuda", vram_gb=16.0), "gpu")                 # another make's card never asks


class ServerStart(unittest.TestCase):
    """The server's start: a Qwen4 run config whose draft layer is Auto (setup writes "drafting": "off" as a placeholder, the mode word "auto") is Auto on the Vulkan engine."""

    def test_the_config_words_that_mean_auto(self):
        from serve import qwen4_kind
        base = {"model_name": GGUF, "arch": "qwen4exp_q4_lite", "backend": "hip", "drafting": "off", "qwen4_mtp": "/m/mtp-rt", "qwen4_mtp_mode": "auto"}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1100"])):
            vk = engine_folder(Path(td) / "vk", "vulkan")
            hip = engine_folder(Path(td) / "hip", "hip")
            self.assertTrue(qwen4_kind.vulkan_auto_dflash2(base, vk))
            self.assertTrue(qwen4_kind.vulkan_auto_dflash2({**base, "drafting": "auto"}, vk))
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2(base, hip))                                  # the HIP engine: unchanged
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2({**base, "drafting": "mtp"}, vk))            # a named drafter stays named
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2({**base, "qwen4_mtp_mode": "on"}, vk))       # `--drafting mtp` / --mtp on
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2({k: v for k, v in base.items() if k != "qwen4_mtp_mode"}, vk))     # `--drafting off` removes the mode word
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2({**base, "mtp": False}, vk))                 # the app's Draft layer switch is off
            self.assertFalse(qwen4_kind.vulkan_auto_dflash2({**base, "model_name": "qwen3.8-flash-next-iq3_s", "arch": "qwen3next"}, vk))

    def start_lines(self, spec: str, backend: str = "vulkan") -> tuple[list, str]:
        """The engine arguments and the server's lines of one Qwen4 start whose config args say `--spec spec` (setup wrote the draft layer's 2), with DFlash2's file here."""
        import contextlib
        import io
        from serve import qwen4_kind, server
        with tempfile.TemporaryDirectory() as td:
            exe = engine_folder(Path(td) / "e", backend)
            (Path(td) / "rt").write_bytes(b"m")
            cfg = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": "qwen4-35b-a3b-compact", "backend": "hip", "drafting": "off",
                   "args": ["--native", "/m/Compact.gguf", "--prefill", "4096", "--spec", spec, "--max-context", "32768"],
                   "qwen4_mtp": str(Path(td) / "rt"), "qwen4_mtp_mode": "auto", "qwen4_mtp_spec": 2}
            out = io.StringIO()
            with mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1100"])), mock.patch.object(drafting, "qwen4_pack_ready", return_value=True), \
                    mock.patch.object(drafting, "decide", side_effect=lambda *a, **k: drafting.Decision("dflash2", "dflash2")), \
                    mock.patch.object(drafting, "qwen4_pack_path", return_value=Path("/m/df2")), mock.patch.object(drafting, "data_dir_of", return_value=Path("/m")), \
                    mock.patch.object(qwen4_kind, "probe", return_value={"arch": "qwen4exp_q4_lite", "images": "1"}), contextlib.redirect_stdout(out):
                args = server.engine_args(cfg, str(exe), announce=True)
        return args, out.getvalue()

    def test_the_spec_setup_wrote_is_replaced_without_an_override_note(self):
        """#10626's note is for a hand edit.  On the Vulkan engine Auto replaces the draft layer's --spec 2 (setup's) by DFlash2's window at every start: no note then,
        and a hand-written --spec is named as overridden by Auto's DFlash2, not by "drafting=off" (the config's placeholder word)."""
        args, lines = self.start_lines("2")
        self.assertIn("--draft", args)
        self.assertEqual(args[args.index("--spec") + 1], "8")
        self.assertNotIn("overridden", lines)
        args, lines = self.start_lines("5")
        self.assertIn("config args has --spec 5, overridden to --spec 8 by drafting=auto (DFlash2 on the AMD Vulkan engine)", lines)
        self.assertNotIn("drafting=off", lines)
        args, lines = self.start_lines("2", backend="hip")                                         # the HIP engine: Auto is the MTP, nothing replaced
        self.assertNotIn("--draft", args)
        self.assertNotIn("overridden", lines)


class SetupFetch(unittest.TestCase):
    """A fresh download of a Qwen4 GGUF build fetches the DFlash2 drafter only where Auto uses it (the Vulkan engine); a start never does (#7918)."""

    def setup_module(self):
        import sys
        terminal = Path(__file__).resolve().parents[2]
        if str(terminal) not in sys.path:
            sys.path.insert(0, str(terminal))
        import setup
        return setup

    def run_fetch(self, *, auto: bool, ready: bool):
        setup = self.setup_module()
        from strata_control import drafting_fetch
        with tempfile.TemporaryDirectory() as td, mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1100"])), \
                mock.patch.object(drafting, "qwen4_vulkan_auto", return_value=auto), mock.patch.object(drafting, "qwen4_pack_ready", return_value=ready), \
                mock.patch.object(drafting, "installed_qwen4_engine_exe", return_value=None), \
                mock.patch.object(drafting_fetch, "ensure_for", return_value=Path(td) / "p") as fetch, mock.patch.object(setup, "say"), mock.patch.object(setup, "ok"):
            setup.qwen4_vulkan_dflash2(Path(td), "UD-Q4_K_XL", "hip", {"vram_gb": 24})
        return fetch

    def test_fetched_on_the_vulkan_engine_only(self):
        fetch = self.run_fetch(auto=True, ready=False)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.kwargs["model_name"], "qwen4-35b-a3b-ud-q4_k_xl")
        self.run_fetch(auto=True, ready=True).assert_not_called()                                      # already here
        self.run_fetch(auto=False, ready=False).assert_not_called()                                    # the HIP engine (Auto is the MTP there): nothing

    def test_nothing_is_fetched_or_said_when_downloads_are_off(self):
        """The stale-config refresh runs setup with STRATA_NO_ACQUIRE=1: no drafter is fetched and no "downloading" or "could not be fetched" line is said."""
        setup = self.setup_module()
        from strata_control import acquisition, drafting_fetch
        with tempfile.TemporaryDirectory() as td, mock.patch.dict(os.environ, {acquisition.ENV: "1"}), mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1100"])), \
                mock.patch.object(drafting, "qwen4_vulkan_auto", return_value=True), mock.patch.object(drafting, "qwen4_pack_ready", return_value=False), \
                mock.patch.object(drafting, "installed_qwen4_engine_exe", return_value=None), \
                mock.patch.object(drafting_fetch, "ensure_for", side_effect=acquisition.AcquisitionRefused("the DFlash2 drafter")) as fetch, \
                mock.patch.object(setup, "say") as say, mock.patch.object(setup, "ok") as ok, mock.patch.object(setup, "warn") as warn:
            setup.qwen4_vulkan_dflash2(Path(td), "UD-Q4_K_XL", "hip", {"vram_gb": 24})
        fetch.assert_not_called()
        say.assert_not_called()
        ok.assert_not_called()
        warn.assert_not_called()


class LaunchDrafter(unittest.TestCase):
    """The launcher reads setup's placeholder "drafting": "off" as the server does: Auto on the Vulkan engine, so DFlash2 is fetched with a fresh model and offered at a start."""

    CFG = {"model_name": "qwen4-35b-a3b-compact", "arch": "qwen4exp_q4_lite", "backend": "hip", "drafting": "off", "qwen4_mtp": "/m/mtp-rt", "qwen4_mtp_mode": "auto", "args": []}

    def mode(self, cfg: dict, *, auto: bool = True, **settings) -> str:
        from strata_cli.launch import settings as S
        from strata_cli.launch.runner import Runner
        r = Runner(S.LaunchSettings(family="qwen4-35b-a3b", model="Compact", **settings), emit=lambda e: None)
        with mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1201"])), mock.patch.object(drafting, "hardware_of_config", return_value=("hip", ["gfx1201"])), \
                mock.patch.object(drafting, "qwen4_vulkan_auto", return_value=auto):
            return drafting.normalize(r.drafting_inputs(cfg)["mode"])

    def test_the_placeholder_is_auto_on_the_vulkan_engine_only(self):
        self.assertEqual(self.mode(self.CFG), "auto")
        self.assertEqual(self.mode(self.CFG, auto=False), "off")                                       # the HIP engine: as before

    def test_a_choice_stays(self):
        self.assertEqual(self.mode(self.CFG, drafting="off"), "off")
        self.assertEqual(self.mode(self.CFG, drafting="mtp"), "mtp")
        self.assertEqual(self.mode(self.CFG, mtp="off"), "off")
        self.assertEqual(self.mode({k: v for k, v in self.CFG.items() if k != "qwen4_mtp_mode"}), "off")   # drafting turned off earlier


class AutoNote(unittest.TestCase):
    def test_no_flash_next_note_when_the_drafter_is_not_here(self):
        with tempfile.TemporaryDirectory() as td, mock.patch.object(drafting, "file_fit", return_value="family"), mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1201"])):
            cfg = {"model_name": "qwen4-35b-a3b-compact", "arch": "qwen4exp_q4_lite", "backend": "hip", "drafting": "auto", "args": ["--native", str(Path(td) / "Compact.gguf")]}
            d = drafting.apply(cfg, engine=engine_folder(Path(td) / "vk", "vulkan"), data_dir=td)
        self.assertEqual((d.drafter, d.note), ("mtp", ""))


class VramReserve(unittest.TestCase):
    """`strata launch --vram-reserve-mib N` (0.2.37): the AMD Vulkan engine keeps 1280 MiB free by itself (generate.cpp kVkAutoReserveMib) and uses a smaller N as given.
    Under 1280 on that engine one plain line says so; the number is still used.  The HIP engine and the other makes say nothing."""

    def launch(self, argv: list, *, vendor: str = "amd", q4_vulkan: bool = False, main_backend: str = "hip"):
        from strata_cli.launch import cmd as C, settings as S
        from strata_control import engine_component as ec
        gpus = [{"vendor": vendor, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "usable": True}]
        comp = mock.Mock(gpus=gpus, usable_gpus=gpus, main_vram_gb=16.0, engine_vendor=vendor)
        word = dict(zip(argv[::2], argv[1::2]))
        s = S.LaunchSettings(family=word["--family"], model=word["--model"], extra={"--vram-reserve-mib": word["--vram-reserve-mib"]})     # what --vram-reserve-mib N writes
        with mock.patch.object(F, "vulkan_engine", return_value=q4_vulkan), \
                mock.patch.object(ec, "status", return_value={"usable": True, "engine": {"backend": main_backend}}):
            return " | ".join(n.text for n in C.vulkan_reserve_notices(s, comp))

    def test_a_reserve_under_1280_is_said_on_the_vulkan_engine(self):
        text = self.launch(["--family", F.FAMILY, "--model", F.GGUF_BUILD, "--vram-reserve-mib", "700"], q4_vulkan=True)
        self.assertIn("1280 MiB", text)
        self.assertIn("AMD Vulkan engine", text)
        text = self.launch(["--family", "qwen", "--model", "q2_0", "--vram-reserve-mib", "512"], main_backend="vulkan")     # Flash-Next on the main engine's Vulkan build
        self.assertIn("1280 MiB", text)

    def test_nothing_is_said_elsewhere(self):
        self.assertEqual(self.launch(["--family", F.FAMILY, "--model", F.GGUF_BUILD, "--vram-reserve-mib", "1280"], q4_vulkan=True), "")
        self.assertEqual(self.launch(["--family", F.FAMILY, "--model", F.GGUF_BUILD, "--vram-reserve-mib", "700"], q4_vulkan=False), "")        # the HIP engine
        self.assertEqual(self.launch(["--family", "qwen", "--model", "q2_0", "--vram-reserve-mib", "512"], main_backend="hip"), "")
        self.assertEqual(self.launch(["--family", "qwen", "--model", "q2_0", "--vram-reserve-mib", "512"], vendor="nvidia", main_backend="vulkan"), "")
        self.assertEqual(self.launch(["--family", "nemochonk", "--model", "Compact", "--vram-reserve-mib", "512"], main_backend="vulkan"), "")  # its own engine

    def test_apply_defaults_says_it(self):
        """The line reaches the person: apply_defaults (run by `strata launch` and the TUI before a start) returns it with the other notices."""
        from strata_cli.launch import cmd as C, settings as S
        gpus = [{"vendor": "amd", "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "usable": True, "arch": "gfx1201"}]
        hw = {"ram_gb": 64.0, "gpus": gpus, "mac": False}
        comp = mock.Mock(raw=hw, ram_gb=64.0, gpus=gpus, usable_gpus=gpus, main_vram_gb=16.0, engine_vendor="amd", other_vendor_note=None, new_card_note=None)
        cat = mock.Mock()
        cat.computer.return_value = comp
        cat.max_context.return_value = F.DEFAULT_CONTEXT
        cat.rows.return_value = []
        for vulkan in (True, False):
            with self.subTest(vulkan=vulkan), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                _s, notes = C.apply_defaults(S.LaunchSettings(family=F.FAMILY, model=F.GGUF_BUILD, extra={"--vram-reserve-mib": "700"}), cat)
                self.assertEqual(sum("1280 MiB" in n.text for n in notes), 1 if vulkan else 0)

    @unittest.skipUnless(os.name != "nt", "the stub engines are shell scripts")
    def test_the_main_engines_vulkan_package_is_found(self):
        """A model of the main engine: the Vulkan package `strata components add-build` added and chose is read from its own manifest (engine_component.status), with no stand-in."""
        from strata_cli.launch import cmd as C, settings as S
        from strata_control import engine_component as ec, local_engine
        from tests.terminal.test_local_engine_build import make_build
        if ec.host_platform() != "linux-x86_64":
            self.skipTest("the Vulkan engine is a Linux x86-64 family")
        comp = mock.Mock(engine_vendor="amd")
        with tempfile.TemporaryDirectory() as td:
            comps = Path(td) / "components"
            for backend, archs, want in (("vulkan", (), True), ("hip", ("gfx1201",), False)):
                with self.subTest(backend=backend), mock.patch.dict(os.environ, {ec.ENV_DIR: str(comps), ec.ENV_BACKEND: "hip"}), \
                        mock.patch.object(ec, "hip_archs_present", return_value=["gfx1201"]), mock.patch.object(ec, "hip_archs_from_pci", return_value=[]):
                    out = local_engine.add_build(comps, make_build(Path(td) / backend, backend=backend, archs=archs), detected="hip")
                    (comps / ec.UPDATE_STATE).parent.mkdir(parents=True, exist_ok=True)
                    (comps / ec.UPDATE_STATE).write_text(json.dumps({"engine": {"pinned": out["folder"]}}), encoding="utf-8")       # chosen (`strata components use FOLDER`)
                    self.assertEqual(ec.status()["engine"]["root"], str(comps / "engine" / out["folder"]))
                    self.assertEqual(C.on_vulkan_main_engine(S.LaunchSettings(family="qwen", model="q2_0"), comp), want)


class SetupReserveAtStart(unittest.TestCase):
    """The `--vram-reserve-mib 512` setup writes for a GGUF build (qwen4_family.GGUF_RUN_ARGS) is left out at the server's start on the AMD Vulkan engine, so the engine keeps its own
    1280 MiB (generate.cpp kVkAutoReserveMib).  The person's own number, any other number and every other engine are unchanged."""

    ARGS = ["--native", "/m/trunk40.gguf", "--expert-cache", "auto", "--prefill", "4096", "--vram-reserve-mib", "512", "--spec", "2"]
    CFG = {"model_name": GGUF, "arch": "qwen4exp_q4_lite", "backend": "hip", "args": ARGS}

    def run_rule(self, cfg=None, args=None, *, on_vulkan=True):
        import contextlib
        import io
        from serve import qwen4_kind
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            got = qwen4_kind.without_vulkan_low_reserve(cfg or self.CFG, list(args or self.ARGS), on_vulkan=on_vulkan)
        return got, out.getvalue()

    def test_setups_512_is_left_out_on_the_vulkan_engine(self):
        got, said = self.run_rule()
        self.assertNotIn("--vram-reserve-mib", got)
        self.assertEqual(got, ["--native", "/m/trunk40.gguf", "--expert-cache", "auto", "--prefill", "4096", "--spec", "2"])
        self.assertIn("AMD Vulkan engine keeps 1280 MiB", said)

    def test_unchanged_elsewhere(self):
        self.assertEqual(self.run_rule(on_vulkan=False), (self.ARGS, ""))                                    # the HIP engine: as before
        for be in ("cuda", "sycl", "metal"):
            self.assertEqual(self.run_rule({**self.CFG, "backend": be})[0], self.ARGS, be)
        other = [("1536" if a == "512" else a) for a in self.ARGS]                                         # the app's 1536 on a 16 GB display card
        self.assertEqual(self.run_rule(args=other)[0], other)
        self.assertEqual(self.run_rule({**self.CFG, "user_args": ["--vram-reserve-mib", "512"]})[0], self.ARGS)       # the person's own 512
        self.assertEqual(self.run_rule({**self.CFG, "vram_reserve_mib": 512})[0], self.ARGS)                           # the app's "GPU memory for other apps"
        self.assertEqual(self.run_rule({**self.CFG, "vram_reserve_mib": 512, "ui_reserve_applied": 512})[0], ["--native", "/m/trunk40.gguf", "--expert-cache", "auto", "--prefill", "4096", "--spec", "2"])
        self.assertEqual(self.run_rule(args=self.ARGS[:6])[0], self.ARGS[:6])                                # no reserve at all

    def test_the_engine_program_decides(self):
        from serve import qwen4_kind
        with tempfile.TemporaryDirectory() as td:
            vk = engine_folder(Path(td) / "vk", "vulkan")
            hip = engine_folder(Path(td) / "hip", "hip")
            self.assertNotIn("--vram-reserve-mib", qwen4_kind.without_vulkan_low_reserve(self.CFG, list(self.ARGS), str(vk), announce=False))
            self.assertEqual(qwen4_kind.without_vulkan_low_reserve(self.CFG, list(self.ARGS), str(hip), announce=False), self.ARGS)

    def test_the_whole_start(self):
        """server.engine_args (the start the app and `strata launch` make): the Vulkan engine's start has no reserve, the HIP engine's keeps setup's 512."""
        import contextlib
        import io
        from serve import qwen4_kind, server
        cfg = {"exe": "component:strata-q4-lite", "arch": "qwen4exp_q4_lite", "model_name": GGUF, "backend": "hip", "drafting": "off",
               "args": list(self.ARGS) + ["--max-context", "32768"]}
        with tempfile.TemporaryDirectory() as td:
            for backend, want in (("vulkan", None), ("hip", "512")):
                exe = engine_folder(Path(td) / backend, backend)
                with self.subTest(backend=backend), mock.patch.object(drafting, "hardware_for", return_value=("hip", ["gfx1201"])), \
                        mock.patch.object(qwen4_kind, "probe", return_value={"arch": "qwen4exp_q4_lite", "images": "1"}), contextlib.redirect_stdout(io.StringIO()):
                    args = server.engine_args(dict(cfg), str(exe), announce=True)
                got = args[args.index("--vram-reserve-mib") + 1] if "--vram-reserve-mib" in args[:-1] else None
                self.assertEqual(got, want)

    def test_the_number_is_the_engines(self):
        from serve import qwen4_kind
        src = (Path(__file__).resolve().parents[3] / "engine" / "src" / "program" / "generate.cpp")
        if not src.is_file():
            self.skipTest("no engine source here")
        self.assertIn(f"constexpr int kVkAutoReserveMib = {qwen4_kind.VULKAN_AUTO_RESERVE_MIB};", src.read_text(encoding="utf-8", errors="replace"))
        app = Path(__file__).resolve().parents[3] / "app" / "host" / "server" / "qwen4.mjs"
        if app.is_file():
            self.assertIn(f"export const QWEN4_VULKAN_AUTO_RESERVE_MIB = {qwen4_kind.VULKAN_AUTO_RESERVE_MIB};", app.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
