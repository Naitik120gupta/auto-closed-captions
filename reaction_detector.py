"""Module 2 demo — Speaker/Scene Reaction Detection.

This script demonstrates the *visual reaction* module of the Intelligent CC pipeline.
Given a video and one or more event timestamps (seconds), it extracts frames around
each event and returns a reaction confidence score in [0, 1].

What counts as a "reaction"?
- Sudden head movement (landmark motion) after the event
- Sustained movement elevation after the event
- Freeze response (drop in movement)
- Sudden mouth opening (gasp)

If no face is detected, it falls back to a simple scene-level frame-difference
heuristic as a proxy for visual disruption.

Notes
-----
- Supports both MediaPipe backends:
  - mp.solutions.face_mesh.FaceMesh (legacy)
  - mediapipe.tasks FaceLandmarker VIDEO mode (newer builds)
- MediaPipe Tasks VIDEO mode requires monotonically increasing timestamps across
  all detect_for_video() calls; we maintain an internal counter to satisfy that.
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


class SpeakerReactionDetector:
    """Visual reaction detector (Module 2)."""

    # MediaPipe facial landmark indices
    NOSE_TIP = 1
    LEFT_EYE = 33
    RIGHT_EYE = 263
    UPPER_LIP = 13
    LOWER_LIP = 14

    FACE_LANDMARKER_TASK_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    )

    def __init__(self):
        self._backend = None
        self.face_mesh = None
        self.face_landmarker = None
        self._tasks_timestamp_ms = 0

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            self._backend = "solutions"
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self._backend = "tasks"
            from mediapipe.tasks.python.core.base_options import BaseOptions
            from mediapipe.tasks.python.vision import face_landmarker
            from mediapipe.tasks.python.vision.core.vision_task_running_mode import (
                VisionTaskRunningMode,
            )

            model_path = self._ensure_face_landmarker_task_model()
            options = face_landmarker.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionTaskRunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self.face_landmarker = face_landmarker.FaceLandmarker.create_from_options(options)

    def __del__(self):
        try:
            if self.face_mesh is not None:
                self.face_mesh.close()
        except Exception:
            pass
        try:
            if self.face_landmarker is not None:
                self.face_landmarker.close()
        except Exception:
            pass

    def _ensure_face_landmarker_task_model(self) -> str:
        cache_dir = Path.home() / ".cache" / "planetread" / "mediapipe"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "face_landmarker.task"
        if model_path.exists() and model_path.stat().st_size > 0:
            return str(model_path)

        urllib.request.urlretrieve(self.FACE_LANDMARKER_TASK_URL, model_path)
        return str(model_path)

    def _face_scale(self, lm) -> float:
        dx = lm[self.LEFT_EYE].x - lm[self.RIGHT_EYE].x
        dy = lm[self.LEFT_EYE].y - lm[self.RIGHT_EYE].y
        return max(math.hypot(dx, dy), 1e-6)

    def _mouth_openness(self, lm) -> float:
        return abs(lm[self.UPPER_LIP].y - lm[self.LOWER_LIP].y)

    def _frame_diff(self, f1: np.ndarray, f2: np.ndarray) -> float:
        g1 = cv2.cvtColor(f1, cv2.COLOR_BGR2GRAY).astype(np.float32)
        g2 = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.mean(np.abs(g1 - g2)))

    def analyze_reaction(
        self,
        video_path: str,
        event_time: float,
        window_before: float = 1.5,
        window_after: float = 2.0,
    ) -> dict:
        """Return reaction confidence + diagnostics for one event."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        dt = 1.0 / fps

        start_frame = int(max(0.0, event_time - window_before) * fps)
        end_frame = int((event_time + window_after) * fps)
        event_frame = int(event_time * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

        before_vel: list[float] = []
        after_vel: list[float] = []
        before_mouth: list[float] = []
        after_mouth: list[float] = []

        prev_nose = None
        prev_vel = 0.0
        prev_frame = None
        scene_diffs_before: list[float] = []
        scene_diffs_after: list[float] = []
        face_detected_frames = 0
        total_frames = 0

        tasks_step_ms = max(1, int(round(dt * 1000)))

        cur = start_frame
        while cur <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break
            total_frames += 1

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks = None

            if self._backend == "solutions":
                results = self.face_mesh.process(rgb)
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
            else:
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = self._tasks_timestamp_ms
                self._tasks_timestamp_ms += tasks_step_ms
                results = self.face_landmarker.detect_for_video(mp_image, timestamp_ms)
                if results.face_landmarks:
                    landmarks = results.face_landmarks[0]

            if landmarks:
                face_detected_frames += 1
                lm = landmarks
                scale = self._face_scale(lm)
                nose = (lm[self.NOSE_TIP].x, lm[self.NOSE_TIP].y)
                mouth = self._mouth_openness(lm)

                if prev_nose is not None:
                    raw_vel = math.hypot(nose[0] - prev_nose[0], nose[1] - prev_nose[1]) / (
                        dt * scale
                    )
                    vel = 0.6 * prev_vel + 0.4 * raw_vel
                    prev_vel = vel
                    if cur < event_frame:
                        before_vel.append(vel)
                        before_mouth.append(mouth)
                    else:
                        after_vel.append(vel)
                        after_mouth.append(mouth)
                prev_nose = nose
            else:
                if prev_frame is not None:
                    diff = self._frame_diff(prev_frame, frame)
                    if cur < event_frame:
                        scene_diffs_before.append(diff)
                    else:
                        scene_diffs_after.append(diff)
                prev_nose, prev_vel = None, 0.0

            prev_frame = frame.copy()
            cur += 1

        cap.release()

        score = 0.0
        basis = "NONE"

        if face_detected_frames > 0 and before_vel and after_vel:
            mu_b = float(np.mean(before_vel))
            std_b = float(np.std(before_vel))

            spike_frames = int(np.sum(np.array(after_vel) > mu_b + 2 * std_b))
            if spike_frames >= 2:
                score += 0.40

            if float(np.mean(after_vel)) > 1.5 * max(mu_b, 1e-6):
                score += 0.25

            if float(np.mean(after_vel)) < 0.5 * max(mu_b, 1e-6) and mu_b > 0.01:
                score += 0.15

            if before_mouth and after_mouth:
                if float(np.mean(after_mouth)) > 1.6 * max(float(np.mean(before_mouth)), 1e-6):
                    score += 0.20
            basis = "FACE"

        elif scene_diffs_before and scene_diffs_after:
            mean_before_diff = float(np.mean(scene_diffs_before))
            mean_after_diff = float(np.mean(scene_diffs_after))
            if mean_after_diff > 2.0 * max(mean_before_diff, 1e-6):
                score += 0.50
            elif mean_after_diff > 1.3 * max(mean_before_diff, 1e-6):
                score += 0.25
            basis = "SCENE_DIFF"

        score = round(min(1.0, score), 3)
        return {
            "event_time": round(float(event_time), 3),
            "reaction_confidence": score,
            "basis": basis,
            "backend": self._backend,
            "face_detected_frames": face_detected_frames,
            "total_frames": total_frames,
        }


def _parse_event_times(times: str | None) -> list[float]:
    if not times:
        return []
    out: list[float] = []
    for part in times.split(","):
        part = part.strip()
        if not part:
            continue
        out.append(float(part))
    return out


def _event_times_from_report(report_path: str) -> list[float]:
    data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    events = data.get("audio_events") or []
    times: list[float] = []
    for ev in events:
        start = float(ev.get("start_time", 0.0))
        end = float(ev.get("end_time", start))
        times.append((start + end) / 2.0)
    return times


def main() -> int:
    p = argparse.ArgumentParser(description="Module 2 demo — visual reaction detection")
    p.add_argument("--video", required=True, help="Path to input video")
    p.add_argument(
        "--times",
        default=None,
        help="Comma-separated event times in seconds (e.g. '0.96,3.6,39.12')",
    )
    p.add_argument(
        "--from-report",
        default=None,
        help="Optional JSON report with audio_events (uses midpoints as event times)",
    )
    p.add_argument("--out", default=None, help="Output JSON path")
    p.add_argument("--window-before", type=float, default=1.5)
    p.add_argument("--window-after", type=float, default=2.0)
    args = p.parse_args()

    times = _parse_event_times(args.times)
    if args.from_report:
        times = _event_times_from_report(args.from_report)
    if not times:
        raise SystemExit("No event times provided. Use --times or --from-report")

    det = SpeakerReactionDetector()
    results = [
        det.analyze_reaction(
            args.video,
            event_time=t,
            window_before=args.window_before,
            window_after=args.window_after,
        )
        for t in times
    ]

    payload = {
        "video": args.video,
        "num_events": len(results),
        "window_before": args.window_before,
        "window_after": args.window_after,
        "results": results,
    }

    out_path = args.out
    if out_path is None:
        out_path = str(Path(args.video).with_suffix("")) + "_module2_reaction_report.json"
    Path(out_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Event time | reaction | basis     | face_frames/total")
    print("-" * 55)
    for r in results:
        print(
            f"{r['event_time']:>8.2f}s | {r['reaction_confidence']:<8.2f} | {r['basis']:<9} | {r['face_detected_frames']}/{r['total_frames']}"
        )
    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())