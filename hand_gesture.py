from __future__ import annotations

from collections import deque
import time
from enum import Enum
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from jarvis.utils import ensure_file_downloaded


class GestureType(str, Enum):
    NONE = "NONE"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"
    POINT = "POINT"
    TWO_FINGERS = "TWO_FINGERS"
    WAVE = "WAVE"


class HandGestureRecognizer:
    """Detects stable hand gestures using MediaPipe solutions or tasks backend."""

    DEFAULT_HAND_TASK_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    )

    def __init__(self, config: dict[str, Any], logger) -> None:
        self.logger = logger
        gesture_cfg = config.get("hand_gesture", {})
        model_cfg = config.get("mediapipe_models", {})

        self.stable_frames = int(gesture_cfg.get("stable_frames", 4))
        self.cooldown_seconds = float(gesture_cfg.get("cooldown_seconds", 0.4))
        self.max_num_hands = int(gesture_cfg.get("max_num_hands", 1))
        self.min_detection_confidence = float(gesture_cfg.get("min_detection_confidence", 0.65))
        self.min_tracking_confidence = float(gesture_cfg.get("min_tracking_confidence", 0.55))
        self.wave_enabled = bool(gesture_cfg.get("wave_enabled", True))
        self.wave_window_seconds = float(gesture_cfg.get("wave_window_seconds", 1.4))
        self.wave_min_amplitude = float(gesture_cfg.get("wave_min_amplitude", 0.07))
        self.wave_min_direction_changes = int(gesture_cfg.get("wave_min_direction_changes", 2))
        self.wave_min_delta = float(gesture_cfg.get("wave_min_delta", 0.006))
        self.wave_cooldown_seconds = float(gesture_cfg.get("wave_cooldown_seconds", 1.2))

        self._backend = "none"
        self._mp_hands = None
        self._mp_draw = None
        self._hands = None
        self._hand_landmarker = None
        self._hand_connections = []

        self._init_backend(model_cfg)

        self._last_raw = GestureType.NONE
        self._stable_count = 0
        self._last_emitted_at = 0.0
        self._last_wave_at = 0.0
        self._palm_x_history: deque[tuple[float, float]] = deque(maxlen=48)

    def _init_backend(self, model_cfg: dict[str, Any]) -> None:
        if hasattr(mp, "solutions"):
            self._backend = "solutions"
            self._mp_hands = mp.solutions.hands
            self._mp_draw = mp.solutions.drawing_utils
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_num_hands,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._hand_connections = list(self._mp_hands.HAND_CONNECTIONS)
            self.logger.info("Hand gesture backend: MediaPipe solutions.")
            return

        try:
            model_path = ensure_file_downloaded(
                model_cfg.get("hand_landmarker_task_path", "data/models/hand_landmarker.task"),
                model_cfg.get("hand_landmarker_task_url", self.DEFAULT_HAND_TASK_MODEL_URL),
                self.logger,
            )
            BaseOptions = mp.tasks.BaseOptions
            HandLandmarker = mp.tasks.vision.HandLandmarker
            HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.IMAGE,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_tracking_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._hand_landmarker = HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            self._hand_connections = [
                (0, 1), (1, 2), (2, 3), (3, 4),
                (0, 5), (5, 6), (6, 7), (7, 8),
                (5, 9), (9, 10), (10, 11), (11, 12),
                (9, 13), (13, 14), (14, 15), (15, 16),
                (13, 17), (17, 18), (18, 19), (19, 20),
                (0, 17),
            ]
            self.logger.info("Hand gesture backend: MediaPipe tasks.")
        except Exception:
            self.logger.exception("MediaPipe hand backend initialization failed.")
            self._backend = "none"

    def close(self) -> None:
        if self._hands is not None:
            self._hands.close()
        if self._hand_landmarker is not None:
            self._hand_landmarker.close()

    def process_frame(
        self, frame: np.ndarray, *, draw: bool = True
    ) -> tuple[GestureType | None, np.ndarray, GestureType, tuple[float, float] | None]:
        emitted: GestureType | None = None
        raw_gesture = GestureType.NONE
        pointer_pos: tuple[float, float] | None = None
        landmarks, handedness = self._detect_landmarks(frame)

        if landmarks:
            raw_gesture = self._classify(landmarks, handedness or "Right")
            emitted = self._debounce(raw_gesture)
            pointer_pos = (float(landmarks[8].x), float(landmarks[8].y))

            if draw:
                self._draw_hand_overlay(frame, landmarks, raw_gesture)
        else:
            self._last_raw = GestureType.NONE
            self._stable_count = 0
            self._palm_x_history.clear()

        return emitted, frame, raw_gesture, pointer_pos

    def _detect_landmarks(self, frame: np.ndarray):
        if self._backend == "none":
            return None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        if self._backend == "solutions" and self._hands is not None:
            result = self._hands.process(rgb)
            if not result.multi_hand_landmarks:
                return None, None
            landmarks = result.multi_hand_landmarks[0].landmark
            handedness = (
                result.multi_handedness[0].classification[0].label
                if result.multi_handedness
                else "Right"
            )
            return landmarks, handedness

        if self._backend == "tasks" and self._hand_landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._hand_landmarker.detect(mp_image)
            if not result.hand_landmarks:
                return None, None
            landmarks = result.hand_landmarks[0]
            handedness = "Right"
            if result.handedness and result.handedness[0]:
                handedness = result.handedness[0][0].category_name or "Right"
            return landmarks, handedness

        return None, None

    def _draw_hand_overlay(self, frame: np.ndarray, landmarks: list[Any], raw_gesture: GestureType) -> None:
        h, w = frame.shape[:2]
        points = []
        for lm in landmarks:
            px, py = int(lm.x * w), int(lm.y * h)
            points.append((px, py))
            cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)

        for a, b in self._hand_connections:
            if a < len(points) and b < len(points):
                cv2.line(frame, points[a], points[b], (255, 180, 0), 1)

        cv2.putText(
            frame,
            f"Gesture: {raw_gesture.value}",
            (20, 190),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )

    def _debounce(self, raw: GestureType) -> GestureType | None:
        now = time.time()
        if raw == GestureType.WAVE:
            if now - self._last_emitted_at >= self.wave_cooldown_seconds:
                self._last_emitted_at = now
                return raw
            return None

        if raw == self._last_raw:
            self._stable_count += 1
        else:
            self._last_raw = raw
            self._stable_count = 1

        if raw == GestureType.NONE:
            return None

        if self._stable_count >= self.stable_frames and now - self._last_emitted_at >= self.cooldown_seconds:
            self._last_emitted_at = now
            return raw
        return None

    def _classify(self, lm: list[Any], handedness: str) -> GestureType:
        index_up = self._is_finger_up(lm, tip=8, pip=6)
        middle_up = self._is_finger_up(lm, tip=12, pip=10)
        ring_up = self._is_finger_up(lm, tip=16, pip=14)
        pinky_up = self._is_finger_up(lm, tip=20, pip=18)
        thumb_up = self._is_thumb_up(lm, handedness=handedness)
        open_finger_count = sum([index_up, middle_up, ring_up, pinky_up, thumb_up])
        is_open_hand = open_finger_count >= 4

        self._update_wave_history(lm)
        if self._is_wave_detected(is_open_hand=is_open_hand):
            return GestureType.WAVE

        if index_up and middle_up and ring_up and pinky_up and thumb_up:
            return GestureType.OPEN_PALM
        if not index_up and not middle_up and not ring_up and not pinky_up:
            return GestureType.FIST
        if index_up and not middle_up and not ring_up and not pinky_up:
            return GestureType.POINT
        if index_up and middle_up and not ring_up and not pinky_up:
            return GestureType.TWO_FINGERS
        return GestureType.NONE

    @staticmethod
    def _is_finger_up(lm: list[Any], *, tip: int, pip: int) -> bool:
        return lm[tip].y < lm[pip].y

    @staticmethod
    def _is_thumb_up(lm: list[Any], *, handedness: str) -> bool:
        tip = lm[4]
        ip = lm[3]
        mcp = lm[2]
        thumb_open_distance = np.linalg.norm(np.array([tip.x, tip.y]) - np.array([mcp.x, mcp.y]))
        if handedness.lower() == "right":
            return tip.x < ip.x and thumb_open_distance > 0.08
        return tip.x > ip.x and thumb_open_distance > 0.08

    def _update_wave_history(self, lm: list[Any]) -> None:
        now = time.time()
        # Palm center is more stable than raw wrist x for wave tracking.
        palm_x = (float(lm[0].x) + float(lm[5].x) + float(lm[17].x)) / 3.0
        self._palm_x_history.append((now, palm_x))

        cutoff = now - self.wave_window_seconds
        while self._palm_x_history and self._palm_x_history[0][0] < cutoff:
            self._palm_x_history.popleft()

    def _is_wave_detected(self, *, is_open_hand: bool) -> bool:
        if not self.wave_enabled or not is_open_hand:
            return False

        now = time.time()
        if now - self._last_wave_at < self.wave_cooldown_seconds:
            return False

        if len(self._palm_x_history) < 6:
            return False

        xs = [x for _, x in self._palm_x_history]
        amplitude = max(xs) - min(xs)
        if amplitude < self.wave_min_amplitude:
            return False

        direction_changes = 0
        prev_sign = 0
        for i in range(1, len(xs)):
            delta = xs[i] - xs[i - 1]
            if abs(delta) < self.wave_min_delta:
                continue
            sign = 1 if delta > 0 else -1
            if prev_sign != 0 and sign != prev_sign:
                direction_changes += 1
            prev_sign = sign

        if direction_changes >= self.wave_min_direction_changes:
            self._last_wave_at = now
            self._palm_x_history.clear()
            return True
        return False
