from __future__ import annotations

import argparse
import threading
import time
import sys
from pathlib import Path
from typing import Any

import cv2

# Allow running as both:
# 1) `python -m jarvis.main` from project root
# 2) `python main.py` from inside the `jarvis` directory
if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jarvis.actions import ActionEngine
from jarvis.ai_brain import AIBrain
from jarvis.face_auth import FaceAnalysis, FaceAuthenticator
from jarvis.hand_gesture import GestureType, HandGestureRecognizer
from jarvis.utils import ConfigManager, DEFAULT_CONFIG_PATH, resolve_project_path, setup_logger, startup_banner
from jarvis.voice_engine import VoiceEngine


class JarvisAssistant:
    """Main multimodal assistant coordinator."""

    def __init__(self, config_path: str) -> None:
        self.config_manager = ConfigManager(config_path)
        self.config: dict[str, Any] = self.config_manager.load()
        self.debug_mode = bool(self.config.get("debug", False))

        log_cfg = self.config.get("logging", {})
        self.logger = setup_logger(
            "jarvis",
            resolve_project_path(log_cfg.get("file_path", "logs/jarvis.log")),
            debug=self.debug_mode,
            max_bytes=int(log_cfg.get("max_bytes", 2 * 1024 * 1024)),
            backup_count=int(log_cfg.get("backup_count", 3)),
        )

        self.stop_event = threading.Event()
        self.shutdown_requested = threading.Event()
        self.voice_command_lock = threading.Lock()
        voice_cfg = self.config.get("voice", {})
        self.voice_mode_enabled = bool(voice_cfg.get("enabled", True))
        self.tts_always_on = bool(voice_cfg.get("tts_always_on", True))

        self.face_auth = FaceAuthenticator(self.config, self.logger)
        self.gesture = HandGestureRecognizer(self.config, self.logger)
        self.voice = VoiceEngine(self.config, self.logger)
        self.brain = AIBrain(self.config, self.logger)
        self.actions = ActionEngine(self.config, self.logger)

        self._model_loader_thread: threading.Thread | None = None
        self._last_gesture_message = "None"
        self._shutdown_complete = False
        self._two_finger_mode = False
        self._last_face_analysis = FaceAnalysis(detected=False)
        self._frame_counter = 0

    def run(self) -> None:
        print(startup_banner())
        self.logger.info("JARVIS startup initiated.")

        try:
            if not self._authenticate_startup():
                print("[SECURITY] Authentication failed. Exiting.")
                self.logger.warning("Startup halted because authentication failed.")
                return

            print("[SECURITY] Authentication successful.")
            print("[SYSTEM] JARVIS is now online.")
            self.logger.info("Authentication successful. Assistant online.")

            voice_started = self.voice.start(self._on_voice_command)
            if not voice_started:
                print("[VOICE] Warning: microphone unavailable. Voice input disabled.")
            self.set_voice_mode(self.voice_mode_enabled, announce=False)
            if self.tts_always_on:
                self.voice.speak("JARVIS online.")

            self._start_model_loader()
            self._vision_loop()
        except KeyboardInterrupt:
            self.logger.info("Keyboard interrupt received.")
        except Exception:
            self.logger.exception("Fatal error in main loop.")
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        if self._shutdown_complete:
            return

        self._shutdown_complete = True
        self.stop_event.set()
        self.logger.info("Shutting down JARVIS modules.")

        self.voice.stop()
        self.gesture.close()
        self.face_auth.close()

        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

        self.logger.info("Shutdown complete.")

    def set_voice_mode(self, enabled: bool, *, announce: bool = True) -> None:
        was_enabled = self.voice_mode_enabled
        self.voice_mode_enabled = enabled
        self.voice.set_active(enabled)

        if was_enabled != enabled:
            self.logger.info("Voice mode set to %s.", "ON" if enabled else "OFF")
            if announce and enabled:
                self.voice.speak("Voice mode activated.")
            if announce and not enabled:
                self.voice.speak("Voice mode deactivated.")

    def _authenticate_startup(self) -> bool:
        camera_index = int(self.config.get("camera_index", 0))
        if not self.face_auth.ensure_reference_ready():
            print("[SECURITY] No enrolled face profile found.")
            print("[SECURITY] Starting one-time enrollment. Look at the webcam.")
            if not self.face_auth.enroll_from_camera(camera_index):
                return False

        print("[SECURITY] Authenticating authorized user...")
        return self.face_auth.authenticate_with_camera(camera_index)

    def _start_model_loader(self) -> None:
        if self._model_loader_thread and self._model_loader_thread.is_alive():
            return
        self._model_loader_thread = threading.Thread(
            target=self.brain.load_model,
            name="AIModelLoader",
            daemon=True,
        )
        self._model_loader_thread.start()

    def _on_voice_command(self, command: str) -> None:
        if self.stop_event.is_set():
            return

        with self.voice_command_lock:
            self.logger.info("Voice command received: %s", command)
            print(f"[USER] {command}")

            action = self.actions.handle_voice_command(command)
            if action.voice_mode is not None:
                self.set_voice_mode(action.voice_mode, announce=False)

            if action.handled:
                if action.response:
                    self._reply(action.response)
                if action.shutdown:
                    self.shutdown_requested.set()
                    self.stop_event.set()
                return

            response = self.brain.generate_response(command)
            self._reply(response)

    def _reply(self, text: str) -> None:
        print(f"[JARVIS] {text}")
        self.logger.info("Assistant response: %s", text)
        if self.tts_always_on or self.voice_mode_enabled:
            self.voice.speak(text)

    def _vision_loop(self) -> None:
        camera_index = int(self.config.get("camera_index", 0))
        perf_cfg = self.config.get("performance", {})
        target_fps = int(perf_cfg.get("target_fps", 20))
        resize_width = int(perf_cfg.get("frame_resize_width", 960))
        face_analysis_interval = int(perf_cfg.get("face_analysis_interval_frames", 2))

        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open webcam at index {camera_index}")

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, target_fps)

        prev_ts = time.perf_counter()
        smooth_fps = 0.0

        self.logger.info("Vision loop started.")

        try:
            while not self.stop_event.is_set() and not self.shutdown_requested.is_set():
                frame_start = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    continue

                frame = cv2.flip(frame, 1)
                if resize_width > 0 and frame.shape[1] > resize_width:
                    scale = resize_width / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                self._frame_counter += 1
                if self._frame_counter % max(1, face_analysis_interval) == 0:
                    self._last_face_analysis = self.face_auth.analyze_frame(frame)
                self._draw_face_overlay(frame, self._last_face_analysis)

                gesture_event, frame, raw_gesture, pointer_pos = self.gesture.process_frame(
                    frame, draw=True
                )

                if raw_gesture == GestureType.TWO_FINGERS and pointer_pos is not None:
                    moved = self.actions.move_mouse_with_finger(pointer_pos)
                    if moved and not self._two_finger_mode:
                        self._two_finger_mode = True
                        self._last_gesture_message = "air mouse active"
                        self.logger.info("Gesture action: air mouse active.")
                else:
                    if self._two_finger_mode:
                        self._two_finger_mode = False
                        self.actions.reset_mouse_tracking()
                        self._last_gesture_message = "air mouse idle"
                if gesture_event is not None:
                    message = self.actions.handle_gesture(gesture_event, self.set_voice_mode)
                    if message:
                        self._last_gesture_message = message
                        self.logger.info("Gesture action: %s", message)
                        if self.debug_mode:
                            print(f"[GESTURE] {message}")

                now = time.perf_counter()
                frame_delta = max(1e-6, now - prev_ts)
                prev_ts = now
                fps = 1.0 / frame_delta
                smooth_fps = fps if smooth_fps == 0.0 else (0.9 * smooth_fps + 0.1 * fps)

                self._draw_status(frame, smooth_fps, raw_gesture)
                cv2.imshow("JARVIS Vision", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self.shutdown_requested.set()
                    break
                if key == ord("d"):
                    self.debug_mode = not self.debug_mode
                    self.logger.setLevel(10 if self.debug_mode else 20)
                    self.logger.info("Debug mode toggled to %s.", self.debug_mode)
                if key == ord("v"):
                    self.set_voice_mode(not self.voice_mode_enabled, announce=False)

                if target_fps > 0:
                    elapsed = time.perf_counter() - frame_start
                    sleep_for = max(0.0, (1.0 / target_fps) - elapsed)
                    if sleep_for > 0:
                        time.sleep(sleep_for)
        finally:
            cap.release()
            self.logger.info("Vision loop terminated.")

    def _draw_status(self, frame, fps: float, raw_gesture: GestureType) -> None:
        voice_text = "ON" if self.voice_mode_enabled else "OFF"
        debug_text = "ON" if self.debug_mode else "OFF"

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Voice: {voice_text} | Debug: {debug_text}",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Raw Gesture: {raw_gesture.value}",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Last Action: {self._last_gesture_message}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
        face_text = (
            f"Face: {self._last_face_analysis.expression}"
            if self._last_face_analysis.detected
            else "Face: NOT DETECTED"
        )
        cv2.putText(
            frame,
            face_text,
            (20, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (120, 255, 120),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Controls: q/Esc=quit | d=debug | v=voice",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    def _draw_face_overlay(self, frame, analysis: FaceAnalysis) -> None:
        if not analysis.detected or analysis.bbox is None:
            return
        x1, y1, x2, y2 = analysis.bbox
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 200, 255), 2)
        if analysis.center is not None:
            cx, cy = analysis.center
            cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)
            cv2.line(frame, (cx - 14, cy), (cx + 14, cy), (0, 255, 255), 1)
            cv2.line(frame, (cx, cy - 14), (cx, cy + 14), (0, 255, 255), 1)
        cv2.putText(
            frame,
            f"Expr: {analysis.expression}",
            (x1, max(20, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (80, 200, 255),
            2,
            cv2.LINE_AA,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JARVIS multimodal assistant")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config.json",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    assistant = JarvisAssistant(config_path=args.config)
    assistant.run()


if __name__ == "__main__":
    main()
