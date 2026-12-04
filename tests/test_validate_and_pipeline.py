"""Unit tests for validate_scene.py, fetch_model.py pure helpers, and merge_av.py."""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import fetch_model
import merge_av
import validate_scene


def _make_glb(gltf_obj: dict) -> bytes:
    """Build a minimal valid GLB v2 binary with a single JSON chunk."""
    jbytes = json.dumps(gltf_obj).encode("utf-8")
    pad = (4 - (len(jbytes) % 4)) % 4
    jbytes += b" " * pad
    total_len = 12 + 8 + len(jbytes)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    chunk_hdr = struct.pack("<II", len(jbytes), 0x4E4F534A)
    return header + chunk_hdr + jbytes


class TestValidateScene(unittest.TestCase):
    def test_bundled_example_manifests_validate(self):
        for rel in (
            "eidoverse/examples/basic_vrm.json",
            "eidoverse/examples/obstacle_course.json",
        ):
            path = os.path.join(ROOT, rel)
            report = validate_scene.validate_scene_file(path)
            self.assertTrue(report.ok, f"{rel} failed validation: {report.errors}")

    def test_missing_script_and_inline_fails(self):
        report = validate_scene.validate_scene_config(
            {"width": 1280, "height": 720, "fps": 30, "duration": 5.0},
            check_files=False,
        )
        self.assertFalse(report.ok)
        self.assertTrue(any("script" in e for e in report.errors))

    def test_inline_script_minimal_valid(self):
        report = validate_scene.validate_scene_config(
            {"inlineScript": "globalThis.setup = async () => {};", "duration": 2.0},
            check_files=False,
        )
        self.assertTrue(report.ok, report.errors)

    def test_rejects_odd_or_nonpositive_dimensions_and_bad_timing(self):
        report = validate_scene.validate_scene_config(
            {
                "inlineScript": "void 0;",
                "width": 1281,
                "height": 0,
                "fps": -10,
                "duration": 0,
            },
            check_files=False,
        )
        self.assertFalse(report.ok)
        joined = "\n".join(report.errors)
        self.assertIn("width", joined)
        self.assertIn("height", joined)
        self.assertIn("fps", joined)
        self.assertIn("duration", joined)

    def test_assets_and_audio_fs_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            script_p = os.path.join(tmp, "scene.js")
            asset_ok = os.path.join(tmp, "prop.glb")
            asset_empty = os.path.join(tmp, "empty.glb")
            audio_ok = os.path.join(tmp, "narration.wav")
            with open(script_p, "w", encoding="utf-8") as f:
                f.write("globalThis.setup = async () => {};\n")
            with open(asset_ok, "wb") as f:
                f.write(b"glTF")
            with open(asset_empty, "wb") as f:
                pass
            with open(audio_ok, "wb") as f:
                f.write(b"RIFF")

            ok_cfg = {
                "script": script_p,
                "assets": {
                    "prop": asset_ok,
                    "remote": "https://example.com/model.glb",
                },
                "audio": audio_ok,
                "tracks": [{"path": audio_ok, "start": 0.5, "duration": 2.0, "volume": 0.8}],
            }
            self.assertTrue(validate_scene.validate_scene_config(ok_cfg).ok)

            bad_cfg = {
                "script": script_p,
                "assets": {
                    "empty": asset_empty,
                    "missing": os.path.join(tmp, "missing.glb"),
                },
                "audio": os.path.join(tmp, "nope.wav"),
                "tracks": [{"path": audio_ok, "start": -1, "duration": 0, "volume": -0.5}],
            }
            rep = validate_scene.validate_scene_config(bad_cfg)
            self.assertFalse(rep.ok)
            self.assertGreaterEqual(len(rep.errors), 6)

    def test_camera_path_and_degenerate_scales(self):
        good = validate_scene.validate_scene_config(
            {
                "inlineScript": "void 0;",
                "duration": 10.0,
                "cameraPath": [
                    {"time": 0.0, "position": [0, 2, 5], "target": [0, 1, 0]},
                    {"time": 5.0, "position": [3, 2, 4], "target": [0, 1, 0]},
                ],
                "scale": 1.5,
                "objects": [{"name": "box", "scale": [1, 2, 3]}],
            },
            check_files=False,
        )
        self.assertTrue(good.ok, good.errors)
        self.assertEqual(good.warnings, [])

        bad = validate_scene.validate_scene_config(
            {
                "inlineScript": "void 0;",
                "duration": 5.0,
                "cameraPath": [
                    {"time": 3.0, "position": [1, 1, 1], "target": [1, 1, 1]},
                    {"time": 1.0, "position": [1, 2], "target": [0, 0, 0]},
                ],
                "scale": 0,
                "props": [{"scale": [1, -2, 1]}],
            },
            check_files=False,
        )
        self.assertFalse(bad.ok)
        joined = "\n".join(bad.errors)
        self.assertIn("degenerate camera ray", joined)
        self.assertIn("earlier than previous", joined)
        self.assertIn("scale must be > 0", joined)
        self.assertIn("props[0].scale", joined)

    def test_cli_exit_code(self):
        ok_path = os.path.join(ROOT, "eidoverse/examples/basic_vrm.json")
        self.assertEqual(validate_scene.main([ok_path]), 0)
        self.assertEqual(validate_scene.main([os.path.join(ROOT, "nonexistent_scene.json")]), 1)


class TestFetchModelHelpers(unittest.TestCase):
    def test_safe_filename(self):
        self.assertEqual(fetch_model._safe_filename("Apollo Lunar Module!"), "apollo_lunar_module")
        self.assertEqual(fetch_model._safe_filename("!!!"), "model")
        self.assertEqual(fetch_model._safe_filename("ArmChair_01"), "armchair_01")

    def test_measure_glb_valid_and_truncated(self):
        gltf = {
            "asset": {"version": "2.0"},
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "accessors": [{"min": [-1.0, 0.0, -2.5], "max": [1.0, 3.0, 2.5]}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            glb_path = os.path.join(tmp, "cube.glb")
            with open(glb_path, "wb") as f:
                f.write(_make_glb(gltf))
            dims = fetch_model._measure_glb(glb_path)
            self.assertEqual(dims, (2.0, 3.0, 5.0))

            gltf_path = os.path.join(tmp, "cube.gltf")
            with open(gltf_path, "w", encoding="utf-8") as f:
                json.dump(gltf, f)
            self.assertEqual(fetch_model._measure_glb(gltf_path), (2.0, 3.0, 5.0))

            trunc_path = os.path.join(tmp, "trunc.glb")
            with open(trunc_path, "wb") as f:
                f.write(b"glTF\x02\x00\x00\x00")
            self.assertIsNone(fetch_model._measure_glb(trunc_path))

    def test_stem_and_vector_helpers(self):
        self.assertEqual(fetch_model._stem("chairs"), "chair")
        self.assertEqual(fetch_model._stem("boxes"), "box")
        self.assertAlmostEqual(fetch_model._cos([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(fetch_model._cos([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertEqual(fetch_model._unit([0.0, 0.0]), [0.0, 0.0])

        cands = [
            {"source": "polyhaven", "relevance": 2.0},
            {"source": "polyhaven", "relevance": 10.0},
            {"source": "nasa", "relevance": 4.0},
            {"source": "nasa", "relevance": 8.0},
        ]
        fetch_model._normalize_relevance(cands)
        self.assertAlmostEqual(cands[0]["relevance_norm"], 0.2)
        self.assertAlmostEqual(cands[1]["relevance_norm"], 1.0)
        self.assertAlmostEqual(cands[2]["relevance_norm"], 0.5)
        self.assertAlmostEqual(cands[3]["relevance_norm"], 1.0)


class TestMergeAvPlan(unittest.TestCase):
    def test_video_longer_than_audio_uses_stream_copy(self):
        cmd, err = merge_av.plan_mux(12.5, 10.0, "v.mp4", "a.wav", "out.mp4", tol=1.0)
        self.assertIsNone(err)
        self.assertIsNotNone(cmd)
        self.assertIn("copy", cmd)
        self.assertNotIn("-filter_complex", cmd)

    def test_small_gap_within_tol_uses_bounded_tpad(self):
        cmd, err = merge_av.plan_mux(9.4, 10.0, "v.mp4", "a.wav", "out.mp4", tol=1.0)
        self.assertIsNone(err)
        self.assertIsNotNone(cmd)
        self.assertIn("-filter_complex", cmd)
        self.assertTrue(any("stop_duration=1.0" in part for part in cmd))

    def test_large_gap_refuses_to_merge(self):
        cmd, err = merge_av.plan_mux(4.0, 10.0, "v.mp4", "a.wav", "out.mp4", tol=1.0)
        self.assertIsNone(cmd)
        self.assertIsNotNone(err)
        self.assertIn("REFUSING TO MERGE", err)


if __name__ == "__main__":
    unittest.main()
