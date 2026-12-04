#!/usr/bin/env python3
"""Headless scene-manifest validator for Eidoverse Video.

Catches broken scene manifests before spending GPU/WebGPU startup time:
- Required script entry (`script` or `inlineScript`)
- Positive, even video dimensions (`width`, `height`) for H.264/NVENC
- Finite, positive `fps` and `duration` (non-degenerate frame count)
- Valid `assets` entries (local files exist and are non-empty, or http(s) URLs)
- Optional `audio` / `audioPath` / `tracks` path and timing validity
- Optional `cameraPath` keyframe ordering, finite 3D vectors, non-degenerate view rays
- Non-degenerate scale values on optional `scale` / `objects` / `entities` / `props`

Stdlib-only. Usage:
    python3 validate_scene.py <scene.json> [--no-fs] [--json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any

ROOT = os.path.dirname(os.path.abspath(__file__))
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_vec3(val: Any) -> bool:
    return (
        isinstance(val, (list, tuple))
        and len(val) == 3
        and all(_is_real_number(x) for x in val)
    )


def _resolve_path(raw_path: str, base_dirs: list[str]) -> str | None:
    if os.path.isabs(raw_path):
        return raw_path if os.path.exists(raw_path) else None
    for base in base_dirs:
        cand = os.path.join(base, raw_path)
        if os.path.exists(cand):
            return cand
    return None


@dataclass
class ValidationReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _validate_scale(value: Any, label: str, report: ValidationReport) -> None:
    if _is_real_number(value):
        if value <= 0:
            report.errors.append(f"{label} must be > 0 (got {value})")
    elif _is_vec3(value):
        if any(c <= 0 for c in value):
            report.errors.append(f"{label} components must all be > 0 (got {list(value)})")
    else:
        report.errors.append(f"{label} must be a positive number or 3-element vector")


def _validate_camera_path(camera_path: Any, duration: float | None, report: ValidationReport) -> None:
    if not isinstance(camera_path, list) or len(camera_path) == 0:
        report.errors.append("cameraPath must be a non-empty list of keyframes")
        return

    prev_time: float | None = None
    for idx, kf in enumerate(camera_path):
        label = f"cameraPath[{idx}]"
        if not isinstance(kf, dict):
            report.errors.append(f"{label} must be an object")
            continue

        t = kf.get("time")
        if t is not None:
            if not _is_real_number(t) or t < 0:
                report.errors.append(f"{label}.time must be a finite number >= 0")
            else:
                if prev_time is not None and t < prev_time:
                    report.errors.append(
                        f"{label}.time ({t}) is earlier than previous keyframe ({prev_time})"
                    )
                if duration is not None and t > duration + 1e-6:
                    report.warnings.append(
                        f"{label}.time ({t}s) exceeds scene duration ({duration}s)"
                    )
                prev_time = float(t)
        elif len(camera_path) > 1:
            report.errors.append(f"{label}.time is required when cameraPath has multiple keyframes")

        pos = kf.get("position")
        tgt = kf.get("target")
        if pos is not None and not _is_vec3(pos):
            report.errors.append(f"{label}.position must be a finite [x, y, z] vector")
        if tgt is not None and not _is_vec3(tgt):
            report.errors.append(f"{label}.target must be a finite [x, y, z] vector")
        if _is_vec3(pos) and _is_vec3(tgt):
            dist_sq = sum((pos[i] - tgt[i]) ** 2 for i in range(3))
            if dist_sq < 1e-12:
                report.errors.append(
                    f"{label} has degenerate camera ray (position == target)"
                )


def _validate_audio(
    cfg: dict[str, Any],
    base_dirs: list[str],
    check_files: bool,
    report: ValidationReport,
) -> None:
    for key in ("audio", "audioPath"):
        if key not in cfg or cfg[key] is None:
            continue
        val = cfg[key]
        if isinstance(val, str):
            if not val.strip() or "\x00" in val:
                report.errors.append(f"{key} must be a non-empty valid path")
            elif check_files and not _URL_RE.match(val):
                resolved = _resolve_path(val, base_dirs)
                if not resolved or not os.path.isfile(resolved):
                    report.errors.append(f"{key} file not found: {val}")
                elif os.path.getsize(resolved) == 0:
                    report.errors.append(f"{key} file is empty (0 bytes): {val}")
        elif isinstance(val, dict):
            path = val.get("path")
            if not isinstance(path, str) or not path.strip() or "\x00" in path:
                report.errors.append(f"{key}.path must be a non-empty valid path")
            elif check_files and not _URL_RE.match(path):
                resolved = _resolve_path(path, base_dirs)
                if not resolved or not os.path.isfile(resolved):
                    report.errors.append(f"{key}.path file not found: {path}")
                elif os.path.getsize(resolved) == 0:
                    report.errors.append(f"{key}.path file is empty (0 bytes): {path}")
            if "duration" in val and (not _is_real_number(val["duration"]) or val["duration"] <= 0):
                report.errors.append(f"{key}.duration must be > 0")
            if "volume" in val and (not _is_real_number(val["volume"]) or val["volume"] < 0):
                report.errors.append(f"{key}.volume must be >= 0")
        else:
            report.errors.append(f"{key} must be a path string or audio object")

    tracks = cfg.get("tracks")
    if tracks is not None:
        if not isinstance(tracks, list):
            report.errors.append("tracks must be a list")
        else:
            for idx, tr in enumerate(tracks):
                label = f"tracks[{idx}]"
                if not isinstance(tr, dict):
                    report.errors.append(f"{label} must be an object")
                    continue
                path = tr.get("path")
                if not isinstance(path, str) or not path.strip() or "\x00" in path:
                    report.errors.append(f"{label}.path must be a non-empty valid path")
                elif check_files and not _URL_RE.match(path):
                    resolved = _resolve_path(path, base_dirs)
                    if not resolved or not os.path.isfile(resolved):
                        report.errors.append(f"{label}.path file not found: {path}")
                    elif os.path.getsize(resolved) == 0:
                        report.errors.append(f"{label}.path file is empty (0 bytes): {path}")
                if "start" in tr and (not _is_real_number(tr["start"]) or tr["start"] < 0):
                    report.errors.append(f"{label}.start must be >= 0")
                if "duration" in tr and (not _is_real_number(tr["duration"]) or tr["duration"] <= 0):
                    report.errors.append(f"{label}.duration must be > 0")
                if "volume" in tr and (not _is_real_number(tr["volume"]) or tr["volume"] < 0):
                    report.errors.append(f"{label}.volume must be >= 0")


def validate_scene_config(
    cfg: Any,
    *,
    base_dir: str | None = None,
    check_files: bool = True,
) -> ValidationReport:
    """Validate a parsed Eidoverse scene manifest dict."""
    report = ValidationReport()
    if not isinstance(cfg, dict):
        report.errors.append("scene manifest must be a JSON object")
        return report

    base_dirs: list[str] = []
    if base_dir:
        base_dirs.append(os.path.abspath(base_dir))
    if ROOT not in base_dirs:
        base_dirs.append(ROOT)
    cwd = os.getcwd()
    if cwd not in base_dirs:
        base_dirs.append(cwd)

    # 1. Script entry: render_scene.mjs requires `script` or `inlineScript`.
    script_path = cfg.get("script")
    inline_script = cfg.get("inlineScript")
    has_script = isinstance(script_path, str) and bool(script_path.strip())
    has_inline = isinstance(inline_script, str) and bool(inline_script.strip())
    if not has_script and not has_inline:
        report.errors.append('config must define a non-empty "script" or "inlineScript"')
    elif has_script:
        if "\x00" in script_path:
            report.errors.append("script path contains null byte")
        elif check_files:
            resolved = _resolve_path(script_path, base_dirs)
            if not resolved or not os.path.isfile(resolved):
                report.errors.append(f"script file not found: {script_path}")
            elif os.path.getsize(resolved) == 0:
                report.errors.append(f"script file is empty (0 bytes): {script_path}")

    # 2. Dimensions & timing.
    width = cfg.get("width", 1280)
    height = cfg.get("height", 720)
    for name, dim in (("width", width), ("height", height)):
        if not _is_int(dim) or dim <= 0:
            report.errors.append(f"{name} must be a positive integer (got {dim!r})")
        elif dim % 2 != 0:
            report.errors.append(f"{name} ({dim}) must be even for H.264/NVENC encoding")

    fps = cfg.get("fps", 30)
    fps_ok = _is_real_number(fps) and 0 < fps <= 240
    if not fps_ok:
        report.errors.append(f"fps must be a finite number in (0, 240] (got {fps!r})")

    duration = cfg.get("duration", 5.0)
    duration_ok = _is_real_number(duration) and duration > 0
    if not duration_ok:
        report.errors.append(f"duration must be a finite number > 0 (got {duration!r})")
    elif fps_ok and math.ceil(duration * fps) < 1:
        report.errors.append("duration * fps produces 0 frames")

    # 3. Output path sanity.
    for out_key in ("outputVideo", "composedOutput", "outputDir"):
        if out_key in cfg and cfg[out_key] is not None:
            val = cfg[out_key]
            if not isinstance(val, str) or not val.strip() or "\x00" in val:
                report.errors.append(f"{out_key} must be a non-empty valid path string")

    # 4. Assets map.
    if "assets" in cfg and cfg["assets"] is not None:
        assets = cfg["assets"]
        if not isinstance(assets, dict):
            report.errors.append("assets must be an object mapping asset keys to paths/URLs")
        else:
            for key, asset_path in assets.items():
                if not isinstance(key, str) or not key.strip():
                    report.errors.append("assets contains an empty asset key")
                    continue
                if not isinstance(asset_path, str) or not asset_path.strip() or "\x00" in asset_path:
                    report.errors.append(f'assets["{key}"] must be a non-empty path or URL')
                    continue
                if check_files and not _URL_RE.match(asset_path):
                    resolved = _resolve_path(asset_path, base_dirs)
                    if not resolved or not os.path.isfile(resolved):
                        report.errors.append(f'assets["{key}"] file not found: {asset_path}')
                    elif os.path.getsize(resolved) == 0:
                        report.errors.append(f'assets["{key}"] file is empty (0 bytes): {asset_path}')

    # 5. Optional cameraPath.
    if "cameraPath" in cfg and cfg["cameraPath"] is not None:
        _validate_camera_path(cfg["cameraPath"], float(duration) if duration_ok else None, report)

    # 6. Optional audio paths / tracks.
    _validate_audio(cfg, base_dirs, check_files, report)

    # 7. Optional top-level or object-level scales (catch zero/negative degenerate scales).
    if "scale" in cfg and cfg["scale"] is not None:
        _validate_scale(cfg["scale"], "scale", report)
    for collection_key in ("objects", "entities", "props"):
        items = cfg.get(collection_key)
        if items is None:
            continue
        if not isinstance(items, list):
            report.errors.append(f"{collection_key} must be a list")
            continue
        for idx, item in enumerate(items):
            if isinstance(item, dict) and "scale" in item and item["scale"] is not None:
                _validate_scale(item["scale"], f"{collection_key}[{idx}].scale", report)

    return report


def validate_scene_file(
    path: str,
    *,
    base_dir: str | None = None,
    check_files: bool = True,
) -> ValidationReport:
    """Load and validate a scene manifest JSON file from disk."""
    report = ValidationReport()
    if not os.path.isfile(path):
        report.errors.append(f"scene manifest file not found: {path}")
        return report
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        report.errors.append(f"failed to parse JSON manifest {path}: {exc}")
        return report

    manifest_dir = os.path.dirname(os.path.abspath(path))
    return validate_scene_config(cfg, base_dir=base_dir or manifest_dir, check_files=check_files)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate an Eidoverse scene manifest JSON before rendering.")
    ap.add_argument("scene", help="Path to scene manifest JSON")
    ap.add_argument("--no-fs", action="store_true", help="Skip checking referenced files on disk")
    ap.add_argument("--json", action="store_true", dest="as_json", help="Output JSON report")
    args = ap.parse_args(argv)

    report = validate_scene_file(args.scene, check_files=not args.no_fs)
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        for w in report.warnings:
            print(f"[WARN] {w}")
        for e in report.errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        if report.ok:
            print(f"[ok] {args.scene} passed validation"
                  + (f" ({len(report.warnings)} warning(s))" if report.warnings else ""))
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
