"""NemoChonk-Nano-95B-A7B on the AMD Vulkan engine (engine/vulkan/nemochonk: `strata-nemochonk` added with `strata components add-build ... --backend vulkan`): the same --serve line
protocol and flags as the HIP engine, but no pictures yet (INFO images=0).  A start on it plans no Vision shard: the launcher resolves pictures to off and says so when they were asked for,
setup fetches no Vision shard and writes no picture keys.  The HIP engine's rules are unchanged."""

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
            self.assertIn("Pictures are not on the AMD Vulkan engine yet", text)
            off = S.LaunchSettings(family="nemochonk", model="Compact", vision="off")
            text = " | ".join(n.text for n in S.check_nemochonk(off, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
            self.assertNotIn("Vulkan", text)
        with mock.patch.object(F, "vulkan_engine", return_value=False), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=24.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 24.0}]))
            self.assertNotIn("Vulkan", text)                                                           # the HIP engine reads pictures: nothing said

    def test_the_fit_notice_plans_no_picture_reader_on_the_vulkan_engine(self):
        """Compact on a 12 GB card with 32 GB of RAM: with the picture reader part of the experts is read from the SSD, without it they fit in video memory and RAM.  The Vulkan engine
        reads no pictures, so with the default pictures (or pictures asked for) it is not told "It runs, slowly"."""
        def notices(vision, vulkan: bool) -> str:
            s = S.LaunchSettings(family="nemochonk", model="Compact", vision=vision)
            with mock.patch.object(F, "vulkan_engine", return_value=vulkan), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                return " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=12.0, ram_gb=32.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 12.0}]))
        for vision in (None, "on"):
            with self.subTest(vision=vision):
                self.assertNotIn("SSD", notices(vision, vulkan=True))
                self.assertIn("part read from the SSD", notices(vision, vulkan=False))             # the HIP engine reads pictures: its plan holds the reader, as before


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

    def test_the_vulkan_engine_never_drafts(self):
        """0.2.36 drafts with DMTP-5 by default on RDNA4 and on `--mtp on`; the Vulkan engine has no DMTP-5: no DMTP5 file is fetched (download fails this test) and no --dmtp5 flag is written."""
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            home_dir = Path(td)
            self.prepare(home_dir, vision_file=False)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp="on")
            self.assertEqual(self.run_install(a, home_dir, True), 0)
            cfg = json.loads((home_dir / "strata-nemochonk-compact.json").read_text(encoding="utf-8"))
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertNotIn("mtp", cfg)                                                               # the person asked for it: no Off is saved

    def test_the_engines_limit_is_not_saved_as_the_persons_off(self):
        """The Vulkan engine cannot draft, but that is not the person's Off: no "mtp": false is written, so a later setup with the HIP engine on an RDNA4 card drafts by default.
        An explicit `--mtp off` is still the person's Off."""
        rdna4 = {"index": 0, "name": "AMD Radeon RX 9070 XT", "vendor": "amd", "arch": "gfx1201", "vram_gb": 16.0, "count": 1}
        with tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            home_dir = Path(td)
            self.prepare(home_dir, vision_file=False, dmtp5_file=True)                                 # the DMTP5 shard is here: the HIP run uses it without a download
            cfg_path = home_dir / "strata-nemochonk-compact.json"
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no")
            self.assertEqual(self.run_install(a, home_dir, True, rdna4), 0)
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertNotIn("--dmtp5", cfg["args"])
            self.assertNotIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn("mtp", cfg)
            self.assertIsNone(a.mtp)                                                                   # the person's word is left as it was
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no")
            self.assertEqual(self.run_install(a, home_dir, False, rdna4), 0)                           # the HIP engine pinned again: drafting is the default on RDNA4
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            self.assertIn("--dmtp5", cfg["args"])
            self.assertIn(F.DMTP5_CONFIG_KEY, cfg)
            self.assertNotIn("mtp", cfg)
            a = ns(models_dir=str(home_dir / "models"), model="Compact", context=65536, vision="no", mtp="off")
            self.assertEqual(self.run_install(a, home_dir, True, rdna4), 0)
            self.assertIs(json.loads(cfg_path.read_text(encoding="utf-8")).get("mtp"), False)          # the person's own Off is kept


class Adopt(unittest.TestCase):
    """`strata launch --model-path` writes the run config itself (adopt.plan).  On the AMD Vulkan engine it writes what setup writes there: no DMTP5 or Vision file, flag or key,
    even with `--mtp on` and both shards beside the pack.  The HIP engine keeps both."""

    def test_the_vulkan_engine_gets_no_drafter_or_picture_keys(self):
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
                    self.assertEqual(cfg["args"], ["--model", str(folder / F.MODEL_FILES["Compact"]), "--ctx", "65536"])
                    for key in keys:
                        self.assertNotIn(key, cfg)
                else:
                    self.assertIn("--dmtp5", cfg["args"])
                    self.assertIn("--vision", cfg["args"])
                    for key in keys:
                        self.assertIn(key, cfg)


class Mcp(unittest.TestCase):
    """Strata's MCP server (tools/strata_mcp.py) tells an agent what an install does.  On the AMD Vulkan engine it says what setup does there: no pictures, no drafting, and a
    download with no Vision or DMTP5 file.  The HIP engine keeps both."""

    def server(self, td: str):
        if str(ROOT / "tools") not in sys.path:
            sys.path.insert(0, str(ROOT / "tools"))
        import strata_mcp as M
        s = M.Strata(Path(td), ROOT)
        hw = {"ram_gb": 128.0, "disk_free_gb": 5000.0, "os": "Linux", "cpu": {"avx2": True, "name": "x"},
              "gpus": [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vendor": "amd", "vram_gb": 24.0, "usable": True, "arch": "gfx1100"}]}
        return M, s, hw

    def test_the_fit_row_and_the_install_plan_follow_the_engine(self):
        for vulkan in (True, False):
            with self.subTest(vulkan=vulkan), tempfile.TemporaryDirectory(prefix="strata-nemo-vk-") as td, mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                    mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all", "STRATA_DATA_DIR": td}):
                M, s, hw = self.server(td)
                row = s.nemochonk_fit_row("Compact", 128.0, s.engine_gpus(hw))
                self.assertEqual(row["vision"], not vulkan)
                self.assertEqual(row["drafting_words"], F.VULKAN_NO_DRAFTING_WORDS if vulkan else None)
                if vulkan:
                    self.assertFalse(row["dmtp5"])
                    self.assertFalse(row["elastic"])                                                     # AMD's rules: no CUDA-only elastic KV
                with mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=5000.0):
                    plan, args = M.Tools(s).install_plan("nemochonk", "Compact", 65536, None, None, None, None, None, None, None, None, mtp="on")
                files = F.files_of("Compact", vision=not vulkan, dmtp5=not vulkan)
                self.assertEqual(plan["download_gb"], round(sum(F.size_of(n) / 1e9 for n in files), 1))
                self.assertEqual(plan["images"], "no" if vulkan else "yes")
                self.assertEqual(args[args.index("--vision") + 1], "no" if vulkan else "yes")


class BuildChoice(unittest.TestCase):
    """The build a computer gets when none is named (nemochonk_fit.recommend): its plan applies CUDA-only rules (elastic KV) unless a backend is given.  On the AMD Vulkan engine setup and
    `strata launch` judge by AMD's rules ("hip") with no drafter; the HIP engine and the other makes keep the call they had."""

    def spy(self):
        from strata_control import nemochonk_fit
        real, seen = nemochonk_fit.plan, []

        def plan(*args, **kw):
            p = real(*args, **kw)
            seen.append((kw.get("backend", "cuda"), kw.get("dmtp5"), p["elastic"]))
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
        self.assertEqual(self.launch(True)[0], ("hip", "off", False))                                  # recommend's plan of Ultra
        self.assertEqual(self.launch(False)[0], ("cuda", None, True))                                  # the HIP engine: the call it had

    def test_strata_launch_plans_no_pictures_on_the_vulkan_engine(self):
        """The Vulkan engine reads no pictures, so setup plans none (install_nemochonk).  `strata launch` with the default pictures must choose the same build: on a 12 GB card with
        48 GB of RAM the picture reader alone moves the choice from Ultra to Compact."""
        from strata_cli.launch import cmd as C
        gpus = [{"vendor": "amd", "name": "AMD Radeon RX 7700 XT", "vram_gb": 12.0, "usable": True}]
        hw = {"ram_gb": 48.0, "gpus": gpus, "mac": False}                                              # no free-RAM figure: the plan by the RAM alone, as setup's
        comp = mock.Mock(raw=hw, ram_gb=48.0, gpus=gpus, usable_gpus=gpus, main_vram_gb=12.0, engine_vendor="amd", other_vendor_note=None, new_card_note=None)
        cat = mock.Mock()
        cat.computer.return_value = comp
        cat.max_context.return_value = F.DEFAULT_CONTEXT
        cat.rows.return_value = []
        for vulkan, want in ((True, "Ultra"), (False, "Compact")):
            with self.subTest(vulkan=vulkan), mock.patch.object(F, "vulkan_engine", return_value=vulkan):
                s, _notes = C.apply_defaults(S.LaunchSettings(family="nemochonk"), cat)
                self.assertEqual(s.model, want)                                                        # the HIP engine reads pictures: its choice is as before

    def test_setup_judges_the_vulkan_engine_by_amds_rules(self):
        for vulkan, want in ((True, ("hip", "off", False)), (False, ("cuda", None, True))):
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
        It is judged by AMD's rules with no drafter on the Vulkan engine too."""
        class Planned(Exception):
            pass
        for vulkan, want in ((True, ("hip", "off", False)), (False, ("cuda", None, True))):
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
    Vulkan engine has no DMTP5 key because the engine cannot draft, not because the person said Off: the refresh says no --mtp word, so it does not save an Off."""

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
    def test_no_dmtp5_by_default_or_on_request_on_the_vulkan_engine(self):
        runner = R.Runner.__new__(R.Runner)
        with mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), mock.patch.object(R.Runner, "nemochonk_on_vulkan", return_value=True), \
                mock.patch.object(R.Runner, "_nemochonk_here", side_effect=AssertionError("the card is not asked on the Vulkan engine")):
            self.assertFalse(runner.nemochonk_dmtp5_default({}))
            self.assertFalse(runner.nemochonk_drafts_here({}))

    def plan_line(self, mtp, vulkan: bool, drafts: bool = False) -> str:
        runner = R.Runner.__new__(R.Runner)
        runner.s = S.LaunchSettings(family="nemochonk", model="Compact", mtp=mtp)
        with mock.patch.object(R.Runner, "is_qwen4", return_value=False), mock.patch.object(R.Runner, "is_ling32", return_value=False), \
                mock.patch.object(R.Runner, "is_nemochonk", return_value=True), mock.patch.object(R.Runner, "nemochonk_on_mac", return_value=False), \
                mock.patch.object(R.Runner, "nemochonk_on_vulkan", return_value=vulkan), mock.patch.object(R.Runner, "nemochonk_dmtp5_default", return_value=False), \
                mock.patch.object(R.Runner, "nemochonk_drafts_here", return_value=drafts):
            return runner.drafting_plan_line()

    def test_the_plan_says_the_engine_not_the_card_has_no_drafting(self):
        """An RX 7900 / 9070 card drafts with the HIP engine: on the Vulkan engine the plan names the engine, never "this graphics card does not draft"."""
        for mtp in ("on", None):
            with self.subTest(mtp=mtp):
                line = self.plan_line(mtp, vulkan=True)
                self.assertIn(F.VULKAN_NO_DRAFTING_WORDS, line)
                self.assertNotIn("graphics card", line)
                self.assertNotIn("this card", line)
        self.assertEqual(self.plan_line("off", vulkan=True), "Drafting: off (--mtp on turns it on)")

    def test_the_hip_engine_keeps_the_card_words(self):
        self.assertEqual(self.plan_line("on", vulkan=False), F.DRAFT_NOT_ON_THIS_CARD_WORDS)
        self.assertEqual(self.plan_line(None, vulkan=False), "Drafting: off (this card does not draft with DMTP-5)")
        self.assertEqual(self.plan_line("on", vulkan=False, drafts=True), "Drafting: DMTP5 (on; downloads a 1 GiB file)")

    def test_the_refused_mtp_on_line_of_a_start_names_the_engine(self):
        """A start with `--mtp on` (Runner.build_config): one line says nothing drafts, and why.  On the Vulkan engine it names the engine, not the card; with the launch notices
        (check_nemochonk) it is said once.  The HIP engine on a card that does not draft keeps its words."""
        from tests.terminal.launch_support import HW_12, Home, catalog
        hw = {**HW_12, "gpus": [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "usable": True, "vendor": "amd", "arch": "gfx1100"}]}
        for vulkan, want in ((True, f"Drafting: off - {F.VULKAN_NO_DRAFTING_WORDS}"), (False, F.DRAFT_NOT_ON_THIS_CARD_WORDS)):
            with self.subTest(vulkan=vulkan), Home() as h, mock.patch.object(F, "vulkan_engine", return_value=vulkan), \
                    mock.patch.object(R.Runner, "nemochonk_drafts_here", return_value=False), mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
                installed = h.base / "strata-nemochonk-compact.json"
                installed.write_text(json.dumps({"exe": "component:" + F.COMPONENT, "arch": F.ARCH, "backend": "hip", "family": F.FAMILY, "port": 8080,
                                                 "args": ["--model", "/m/" + F.MODEL_FILES["Compact"], "--ctx", "65536"]}), encoding="utf-8")
                s = S.LaunchSettings(family="nemochonk", model="Compact", name="vk", mtp="on", vision="off")
                seen = []
                r = R.Runner(s, catalog=catalog(hw), emit=seen.append)
                cfg = json.loads(r.build_config(installed).read_text(encoding="utf-8"))
                self.assertNotIn("--dmtp5", cfg["args"])
                said = [e.text for e in seen if "draft" in e.text.lower()]
                self.assertEqual(said, [want])
                notes = S.check_nemochonk(s, vram_gb=24.0, ram_gb=64.0, vendor="amd", cards=hw["gpus"])
                self.assertFalse([n for n in notes if "draft" in n.text.lower()])                       # not said a second time


class NoticesDrafting(unittest.TestCase):
    def notices(self, mtp, vulkan: bool):
        from strata_control import nemochonk_fit
        s = S.LaunchSettings(family="nemochonk", model="Compact", vision="off", mtp=mtp)
        real = nemochonk_fit.plan
        seen = []

        def spy(*args, **kw):
            seen.append(kw.get("dmtp5"))
            return real(*args, **kw)
        with mock.patch.object(F, "vulkan_engine", return_value=vulkan), mock.patch.object(nemochonk_fit, "plan", side_effect=spy), \
                mock.patch.dict(os.environ, {F.BACKENDS_ENV: "all"}):
            text = " | ".join(n.text for n in S.check_nemochonk(s, vram_gb=16.0, ram_gb=128.0, vendor="amd", cards=[{"vendor": "amd", "vram_gb": 16.0}]))
        return text, seen

    def test_the_plan_holds_no_drafter_on_the_vulkan_engine(self):
        """`--mtp on` is said once, by the Runner (LaunchDrafting): no notice says it a second time."""
        text, seen = self.notices("on", vulkan=True)
        self.assertNotIn("Vulkan", text)
        self.assertEqual(seen, ["off"])
        text, seen = self.notices(None, vulkan=True)
        self.assertNotIn("Vulkan", text)
        self.assertEqual(seen, ["off"])

    def test_the_hip_engine_plans_the_persons_word(self):
        for mtp in ("on", None):
            with self.subTest(mtp=mtp):
                text, seen = self.notices(mtp, vulkan=False)
                self.assertNotIn("Vulkan", text)
                self.assertEqual(seen, [mtp])


if __name__ == "__main__":
    unittest.main()
