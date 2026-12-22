"""Unit tests for pluggable image & video backends, routing, and template workflows."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from film_studio.backends import (
    BackendConfigError,
    ImageGenRequest,
    VideoGenRequest,
    build_backend_registries,
)
from film_studio.backends.minimax_h3_video import build_minimax_h3_graph
from film_studio.backends.moss_image import build_moss_image_graph
from film_studio.backends.template_backend import render_workflow_template
from film_studio.comfy_client import ComfyClient
from film_studio.config import BackendsConfig, PathsConfig, StudioConfig


class _FakeResp:
    def __init__(self, ok: bool, data: dict) -> None:
        self.ok = ok
        self.status_code = 200 if ok else 500
        self._data = data
        self.text = json.dumps(data)

    def json(self) -> dict:
        return self._data


class _MockComfySession:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.submitted: list[dict] = []
        self._seq = 0

    def post(self, url: str, files=None, data=None, json=None, timeout=None):
        if url.endswith("/upload/image"):
            return _FakeResp(True, {"name": files["image"][0]})
        if url.endswith("/prompt"):
            self._seq += 1
            self.submitted.append(json["prompt"])
            out_img = f"tpl_out_{self._seq}.png"
            Image.new("RGB", (32, 32), color=(40, 80, 120)).save(self.out_dir / out_img)
            out_vid = f"h3_out_{self._seq}-audio.mp4"
            (self.out_dir / out_vid).write_bytes(b"fake-mp4")
            return _FakeResp(True, {"prompt_id": f"p_{self._seq}"})
        return _FakeResp(404, {})

    def get(self, url: str, params=None, timeout=None):
        if "/history/" in url:
            pid = url.rsplit("/", 1)[-1]
            idx = int(pid.split("_")[1])
            return _FakeResp(
                True,
                {
                    pid: {
                        "status": {"status_str": "success"},
                        "outputs": {
                            "99": {"images": [{"filename": f"tpl_out_{idx}.png", "subfolder": ""}]},
                            "364": {"gifs": [{"filename": f"h3_out_{idx}-audio.mp4", "subfolder": ""}]},
                        },
                    }
                },
            )
        return _FakeResp(404, {})


class TestPluggableBackends(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.comfy_root = self.root / "comfy"
        (self.comfy_root / "ComfyUI" / "output").mkdir(parents=True)
        self.ref_img = self.root / "ref.png"
        Image.new("RGB", (32, 32), color=(200, 100, 100)).save(self.ref_img)
        self.guide_img = self.root / "guide.png"
        Image.new("RGB", (32, 32), color=(100, 200, 100)).save(self.guide_img)
        self.ref_wav = self.root / "voice.wav"
        self.ref_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_routing_qwen21_moss_and_custom_template_backend(self) -> None:
        tpl_path = self.root / "custom_t2i.json"
        tpl_path.write_text(
            json.dumps(
                {
                    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
                    "2": {
                        "class_type": "EmptyLatentImage",
                        "inputs": {"width": "{{width}}", "height": "{{height}}", "seed": "{{seed}}"},
                    },
                    "3": {"class_type": "LoadImage", "inputs": {"image": "{{ref_image_1}}"}},
                    "99": {"class_type": "SaveImage", "inputs": {"filename_prefix": "{{filename_prefix}}"}},
                }
            ),
            encoding="utf-8",
        )

        # Verify render_workflow_template preserves integer types
        rendered = render_workflow_template(
            json.loads(tpl_path.read_text(encoding="utf-8")),
            {
                "prompt": "sunlit cafe",
                "width": 1344,
                "height": 768,
                "seed": 12345,
                "ref_image_1": "ref.png",
                "filename_prefix": "PRE",
            },
        )
        self.assertIsInstance(rendered["2"]["inputs"]["width"], int)
        self.assertEqual(rendered["2"]["inputs"]["width"], 1344)
        self.assertEqual(rendered["3"]["inputs"]["image"], "ref.png")

        cfg = StudioConfig(
            root_dir=self.root,
            paths=PathsConfig(comfy_portable_root=self.comfy_root),
            backends=BackendsConfig(
                image_routing={
                    "character_t2i": "moss",
                    "character_ref": "custom_tpl",
                    "scene_t2i": "moss",
                    "keyframe_compose": "qwen21",
                },
                video_default="minimax_h3",
                image_presets={
                    "qwen21": {"type": "qwen21"},
                    "moss": {"type": "moss"},
                    "custom_tpl": {
                        "type": "template_image",
                        "template_path": str(tpl_path),
                        "output_node_id": "99",
                    },
                },
                video_presets={"minimax_h3": {"type": "minimax_h3"}},
            ),
        )
        session = _MockComfySession(cfg.comfy_output_dir)
        comfy = ComfyClient(cfg, http_session=session, sleep_fn=lambda _s: None)
        img_reg, vid_reg = build_backend_registries(cfg, comfy)

        self.assertEqual(img_reg.resolve("scene_t2i").name, "moss")
        self.assertEqual(img_reg.resolve("character_ref").name, "custom_tpl")
        self.assertEqual(img_reg.resolve("keyframe_compose").name, "qwen21")
        self.assertEqual(vid_reg.resolve().name, "minimax_h3")

        out_tpl = img_reg.generate(
            ImageGenRequest(
                task_type="character_ref",
                prompt="custom maid",
                dest_path=self.root / "out_tpl.png",
                ref_image_paths=[self.ref_img],
                width=864,
                height=1152,
                seed=7,
            )
        )
        self.assertTrue(out_tpl.is_file())
        self.assertEqual(session.submitted[-1]["2"]["inputs"]["width"], 864)

        moss_g = build_moss_image_graph(prompt="empty cafe", width=1344, height=768, seed=1)
        self.assertEqual(moss_g["11"]["inputs"]["type"], "moss_image")
        self.assertEqual(moss_g["23"]["inputs"]["sampler_name"], "er_sde")

        with self.assertRaises(BackendConfigError):
            img_reg.resolve("scene_t2i", override="nonexistent")

    def test_minimax_h3_graph_bindings_and_add_guide(self) -> None:
        graph = build_minimax_h3_graph(
            prompt_text="In <Picture 2>, <Picture 1> smiles warmly.",
            uploaded_image_names=["char_01.png", "scene_01.png"],
            uploaded_audio_names=["voice.wav"],
            guide_frame_name="guide.png",
            guide_frame_idx=0,
            aspect="16:9",
            megapixels=0.5,
            duration_sec=5.0,
            steps=12,
            seed=42,
        )
        self.assertEqual(graph["500"]["inputs"]["image"], "char_01.png")
        self.assertEqual(graph["501"]["inputs"]["image"], "scene_01.png")
        self.assertEqual(graph["265"]["inputs"]["ref_images.ref_image_0"], ["500", 0])
        self.assertEqual(graph["265"]["inputs"]["ref_images.ref_image_1"], ["501", 0])
        self.assertEqual(graph["550"]["inputs"]["audio"], "voice.wav")
        self.assertEqual(graph["265"]["inputs"]["ref_audios.ref_audio_0"], ["550", 0])
        self.assertEqual(graph["600"]["inputs"]["image"], "guide.png")
        self.assertEqual(graph["601"]["class_type"], "MiniMaxH3AddGuide")
        self.assertEqual(graph["601"]["inputs"]["positive"], ["265", 0])
        self.assertEqual(graph["328"]["inputs"]["conditioning"], ["601", 0])
        self.assertEqual(graph["397"]["inputs"]["positive"], ["601", 0])

        # Verify VideoBackend.generate picks *-audio.mp4
        cfg = StudioConfig(root_dir=self.root, paths=PathsConfig(comfy_portable_root=self.comfy_root))
        session = _MockComfySession(cfg.comfy_output_dir)
        comfy = ComfyClient(cfg, http_session=session, sleep_fn=lambda _s: None)
        _, vid_reg = build_backend_registries(cfg, comfy)
        out_mp4 = vid_reg.generate(
            VideoGenRequest(
                prompt="test",
                dest_path=self.root / "shot.mp4",
                ref_image_paths=[self.ref_img],
                ref_audio_paths=[self.ref_wav],
                guide_frame_path=self.guide_img,
            )
        )
        self.assertTrue(out_mp4.is_file())

    def test_minimax_h3_aspect_map_matches_comfy_resolution_selector(self) -> None:
        expected = {
            "16:9": "16:9 (Widescreen)",
            "9:16": "9:16 (Portrait Widescreen)",
            "1:1": "1:1 (Square)",
            "4:3": "4:3 (Standard)",
            "3:4": "3:4 (Portrait Standard)",
        }
        for short_ratio, comfy_label in expected.items():
            g = build_minimax_h3_graph(
                prompt_text="test",
                uploaded_image_names=["char_01.png"],
                aspect=short_ratio,
            )
            self.assertEqual(g["252"]["inputs"]["aspect_ratio"], comfy_label)
