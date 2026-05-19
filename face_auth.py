from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from jarvis.utils import ensure_file_downloaded, resolve_project_path


@dataclass
class AuthenticationResult:
    authorized: bool
    score: float | None


@dataclass
class FaceAnalysis:
    detected: bool
    bbox: tuple[int, int, int, int] | None = None
    center: tuple[int, int] | None = None
    expression: str = "UNKNOWN"


class FaceAuthenticator:
    """Single-user face auth + live face tracking + basic expression analysis."""

    DEFAULT_LANDMARK_IDS = [33, 133, 362, 263, 1, 61, 291, 199, 10, 152, 234, 454, 78, 308, 14, 13]
    DEFAULT_FACE_TASK_MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/latest/face_landmarker.task"
    )

    def __init__(self, config: dict[str, Any], logger) -> None:
        self.logger = logger
        auth_cfg = config.get("authorized_user", {})
        face_cfg = config.get("face_auth", {})
        tracking_cfg = config.get("face_tracking", {})
        model_cfg = config.get("mediapipe_models", {})

        self.user_name = auth_cfg.get("name", "AuthorizedUser")
        self.embedding_path = resolve_project_path(auth_cfg.get("embedding_path", "data/authorized_face.npy"))
        self.appearance_path = resolve_project_path(
            auth_cfg.get("appearance_path", "data/authorized_face_appearance.npy")
        )
        reference_image_path = auth_cfg.get("reference_image_path", "")
        self.reference_image_path = resolve_project_path(reference_image_path) if reference_image_path else None
        self.auto_build_from_reference_image = bool(
            auth_cfg.get("auto_build_from_reference_image", True)
        )
        self.samples_required = int(auth_cfg.get("samples_required", 25))
        self.match_threshold = float(auth_cfg.get("match_threshold", 0.16))
        self.appearance_threshold = float(auth_cfg.get("appearance_threshold", 0.84))
        self.required_consecutive = int(auth_cfg.get("consecutive_frames_required", 5))
        self.auth_timeout_seconds = int(face_cfg.get("auth_timeout_seconds", 20))
        self.sample_interval = float(face_cfg.get("enroll_sample_interval_seconds", 0.12))
        self.landmark_ids = face_cfg.get("mesh_landmark_ids", self.DEFAULT_LANDMARK_IDS)
        self.min_detection_confidence = float(face_cfg.get("min_detection_confidence", 0.6))
        self.min_tracking_confidence = float(face_cfg.get("min_tracking_confidence", 0.5))
        self.min_face_width_ratio = float(face_cfg.get("min_face_width_ratio", 0.20))
        self.min_face_height_ratio = float(face_cfg.get("min_face_height_ratio", 0.24))
        self.min_eye_open_ratio = float(face_cfg.get("min_eye_open_ratio", 0.015))
        self.max_roll_ratio = float(face_cfg.get("max_roll_ratio", 0.10))

        self.face_tracking_enabled = bool(tracking_cfg.get("enabled", True))
        self.expression_enabled = bool(tracking_cfg.get("expression_enabled", True))
        self.tracking_smoothing = float(tracking_cfg.get("smoothing", 0.45))
        self._smoothed_center: tuple[float, float] | None = None

        self._backend = "none"
        self._face_mesh = None
        self._face_landmarker = None
        self._init_backend(model_cfg)
        self.reference_embedding: np.ndarray | None = self._load_reference_embedding()
        self.reference_appearance: np.ndarray | None = self._load_reference_appearance()
        if self.reference_embedding is None and self.auto_build_from_reference_image:
            self.reference_embedding = self._build_reference_from_image()

    def _init_backend(self, model_cfg: dict[str, Any]) -> None:
        if hasattr(mp, "solutions"):
            self._backend = "solutions"
            self._face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self.logger.info("Face auth backend: MediaPipe solutions.")
            return

        try:
            model_path = ensure_file_downloaded(
                model_cfg.get("face_landmarker_task_path", "data/models/face_landmarker.task"),
                model_cfg.get("face_landmarker_task_url", self.DEFAULT_FACE_TASK_MODEL_URL),
                self.logger,
            )
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            RunningMode = mp.tasks.vision.RunningMode

            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(model_path)),
                running_mode=RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=self.min_detection_confidence,
                min_face_presence_confidence=self.min_tracking_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._face_landmarker = FaceLandmarker.create_from_options(options)
            self._backend = "tasks"
            self.logger.info("Face auth backend: MediaPipe tasks.")
        except Exception:
            self.logger.exception("MediaPipe face backend initialization failed.")
            self._backend = "none"

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()
        if self._face_landmarker is not None:
            self._face_landmarker.close()

    def is_enrolled(self) -> bool:
        return self.reference_embedding is not None and self.reference_appearance is not None

    def ensure_reference_ready(self) -> bool:
        if self.reference_embedding is not None:
            return self.reference_appearance is not None
        if self.auto_build_from_reference_image:
            self.reference_embedding = self._build_reference_from_image()
        return self.reference_embedding is not None and self.reference_appearance is not None

    def analyze_frame(self, frame: np.ndarray) -> FaceAnalysis:
        if not self.face_tracking_enabled:
            return FaceAnalysis(detected=False)

        landmarks = self._detect_landmarks(frame)
        if landmarks is None:
            self._smoothed_center = None
            return FaceAnalysis(detected=False, expression="NO_FACE")

        h, w = frame.shape[:2]
        xs = np.array([lm.x for lm in landmarks], dtype=np.float32)
        ys = np.array([lm.y for lm in landmarks], dtype=np.float32)
        x1 = int(max(0, np.min(xs) * w))
        y1 = int(max(0, np.min(ys) * h))
        x2 = int(min(w - 1, np.max(xs) * w))
        y2 = int(min(h - 1, np.max(ys) * h))

        cx = float(landmarks[1].x * w)
        cy = float(landmarks[1].y * h)
        if self._smoothed_center is None:
            sx, sy = cx, cy
        else:
            alpha = min(0.95, max(0.05, self.tracking_smoothing))
            sx = (1.0 - alpha) * self._smoothed_center[0] + alpha * cx
            sy = (1.0 - alpha) * self._smoothed_center[1] + alpha * cy
        self._smoothed_center = (sx, sy)

        expression = self._estimate_expression(landmarks) if self.expression_enabled else "TRACKING"
        return FaceAnalysis(
            detected=True,
            bbox=(x1, y1, x2, y2),
            center=(int(sx), int(sy)),
            expression=expression,
        )

    def enroll_from_camera(self, camera_index: int = 0) -> bool:
        if self.auto_build_from_reference_image and self.reference_image_path is not None:
            built = self._build_reference_from_image()
            if built is not None:
                self.reference_embedding = built
                return True

        cap = self._open_camera(camera_index)
        if cap is None:
            return False

        window_name = "JARVIS Face Enrollment"
        captured_embeddings: list[np.ndarray] = []
        captured_appearances: list[np.ndarray] = []
        last_capture = 0.0

        self.logger.info("Starting face enrollment for %s (%d samples required).", self.user_name, self.samples_required)

        try:
            while len(captured_embeddings) < self.samples_required:
                ok, frame = cap.read()
                if not ok:
                    continue

                frame = cv2.flip(frame, 1)
                embedding, appearance = self._extract_features(frame)
                now = time.time()

                if (
                    embedding is not None
                    and appearance is not None
                    and now - last_capture >= self.sample_interval
                ):
                    captured_embeddings.append(embedding)
                    captured_appearances.append(appearance)
                    last_capture = now

                self._draw_enrollment_overlay(frame, len(captured_embeddings))
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self.logger.warning("Face enrollment cancelled by user.")
                    return False

            reference = np.mean(np.vstack(captured_embeddings), axis=0)
            reference /= np.linalg.norm(reference) + 1e-6
            self.reference_embedding = reference.astype(np.float32)
            reference_appearance = np.mean(np.vstack(captured_appearances), axis=0)
            reference_appearance /= np.linalg.norm(reference_appearance) + 1e-6
            self.reference_appearance = reference_appearance.astype(np.float32)
            self._save_reference_embedding(self.reference_embedding)
            self._save_reference_appearance(self.reference_appearance)
            self.logger.info("Face enrollment complete. Profile saved to %s", self.embedding_path)
            return True
        except Exception:
            self.logger.exception("Face enrollment failed unexpectedly.")
            return False
        finally:
            cap.release()
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    def authenticate_with_camera(self, camera_index: int = 0, timeout_seconds: int | None = None) -> bool:
        if self.reference_embedding is None:
            self.logger.error("No enrolled face profile found.")
            return False

        cap = self._open_camera(camera_index)
        if cap is None:
            return False

        timeout = timeout_seconds or self.auth_timeout_seconds
        consecutive_matches = 0
        started_at = time.time()
        window_name = "JARVIS Authentication"

        self.logger.info(
            "Authenticating user %s (threshold=%.4f, required consecutive=%d).",
            self.user_name,
            self.match_threshold,
            self.required_consecutive,
        )

        try:
            while time.time() - started_at < timeout:
                ok, frame = cap.read()
                if not ok:
                    continue

                frame = cv2.flip(frame, 1)
                result = self.authenticate_frame(frame)
                consecutive_matches = consecutive_matches + 1 if result.authorized else 0

                self._draw_auth_overlay(
                    frame,
                    result.score,
                    consecutive_matches,
                    timeout - int(time.time() - started_at),
                )
                cv2.imshow(window_name, frame)

                if consecutive_matches >= self.required_consecutive:
                    self.logger.info("Authentication succeeded for %s.", self.user_name)
                    return True

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self.logger.warning("Authentication interrupted by user.")
                    return False

            self.logger.warning("Authentication timed out.")
            return False
        except Exception:
            self.logger.exception("Authentication failed unexpectedly.")
            return False
        finally:
            cap.release()
            try:
                cv2.destroyWindow(window_name)
            except cv2.error:
                pass

    def authenticate_frame(self, frame: np.ndarray) -> AuthenticationResult:
        if self.reference_embedding is None or self.reference_appearance is None:
            return AuthenticationResult(authorized=False, score=None)
        embedding, appearance = self._extract_features(frame)
        if embedding is None or appearance is None:
            return AuthenticationResult(authorized=False, score=None)
        distance = self._cosine_distance(embedding, self.reference_embedding)
        appearance_similarity = self._cosine_similarity(appearance, self.reference_appearance)
        authorized = (
            distance <= self.match_threshold
            and appearance_similarity >= self.appearance_threshold
        )
        return AuthenticationResult(
            authorized=authorized,
            score=distance,
        )

    def _detect_landmarks(self, frame: np.ndarray):
        if self._backend == "none":
            return None

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self._backend == "solutions" and self._face_mesh is not None:
            result = self._face_mesh.process(rgb_frame)
            if result.multi_face_landmarks:
                return result.multi_face_landmarks[0].landmark
            return None

        if self._backend == "tasks" and self._face_landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._face_landmarker.detect(mp_image)
            if result.face_landmarks:
                return result.face_landmarks[0]
            return None

        return None

    def _extract_features(self, frame: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        landmarks = self._detect_landmarks(frame)
        if landmarks is None:
            return None, None

        if not self._passes_face_quality_checks(frame, landmarks):
            return None, None

        coords = np.array(
            [[landmarks[idx].x, landmarks[idx].y, landmarks[idx].z] for idx in self.landmark_ids],
            dtype=np.float32,
        )
        left_eye = np.array([landmarks[33].x, landmarks[33].y, landmarks[33].z], dtype=np.float32)
        right_eye = np.array([landmarks[263].x, landmarks[263].y, landmarks[263].z], dtype=np.float32)
        nose_tip = np.array([landmarks[1].x, landmarks[1].y, landmarks[1].z], dtype=np.float32)

        face_scale = np.linalg.norm(left_eye - right_eye) + 1e-6
        normalized = (coords - nose_tip) / face_scale
        embedding = normalized.flatten()
        embedding /= np.linalg.norm(embedding) + 1e-6
        appearance = self._extract_face_appearance(frame, landmarks)
        return embedding.astype(np.float32), appearance

    def _passes_face_quality_checks(self, frame: np.ndarray, landmarks: list[Any]) -> bool:
        h, w = frame.shape[:2]
        xs = np.array([lm.x for lm in landmarks], dtype=np.float32)
        ys = np.array([lm.y for lm in landmarks], dtype=np.float32)
        face_width_ratio = float(np.max(xs) - np.min(xs))
        face_height_ratio = float(np.max(ys) - np.min(ys))
        if face_width_ratio < self.min_face_width_ratio or face_height_ratio < self.min_face_height_ratio:
            return False

        eye_dist = self._dist(landmarks, 33, 263) + 1e-6
        eye_open_l = self._dist(landmarks, 159, 145) / eye_dist
        eye_open_r = self._dist(landmarks, 386, 374) / eye_dist
        if eye_open_l < self.min_eye_open_ratio or eye_open_r < self.min_eye_open_ratio:
            return False

        left_eye_y = (landmarks[33].y + landmarks[133].y) * 0.5
        right_eye_y = (landmarks[362].y + landmarks[263].y) * 0.5
        if abs(left_eye_y - right_eye_y) > self.max_roll_ratio:
            return False

        nose = landmarks[1]
        mouth_upper = landmarks[13]
        chin = landmarks[152]
        nose_to_mouth = abs(float(mouth_upper.y - nose.y))
        mouth_to_chin = abs(float(chin.y - mouth_upper.y))
        if mouth_to_chin < 0.04 or nose_to_mouth < 0.03:
            return False

        return True

    def _extract_face_appearance(self, frame: np.ndarray, landmarks: list[Any]) -> np.ndarray | None:
        h, w = frame.shape[:2]
        xs = np.array([lm.x for lm in landmarks], dtype=np.float32)
        ys = np.array([lm.y for lm in landmarks], dtype=np.float32)
        x1 = int(max(0, (np.min(xs) - 0.05) * w))
        y1 = int(max(0, (np.min(ys) - 0.08) * h))
        x2 = int(min(w - 1, (np.max(xs) + 0.05) * w))
        y2 = int(min(h - 1, (np.max(ys) + 0.08) * h))
        if x2 <= x1 or y2 <= y1:
            return None

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        resized = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        vector = resized.astype(np.float32).reshape(-1)
        vector -= float(np.mean(vector))
        norm = np.linalg.norm(vector) + 1e-6
        vector /= norm
        return vector.astype(np.float32)

    def _estimate_expression(self, lm: list[Any]) -> str:
        eye_dist = self._dist(lm, 33, 263) + 1e-6
        mouth_width = self._dist(lm, 61, 291) / eye_dist
        mouth_open = self._dist(lm, 13, 14) / eye_dist
        eye_open_l = self._dist(lm, 159, 145) / eye_dist
        eye_open_r = self._dist(lm, 386, 374) / eye_dist
        eye_open = (eye_open_l + eye_open_r) / 2.0

        if mouth_open > 0.12 and eye_open > 0.035:
            return "SURPRISED"
        if mouth_width > 0.52 and mouth_open > 0.03:
            return "SMILING"
        if eye_open < 0.017:
            return "BLINK"
        return "NEUTRAL"

    @staticmethod
    def _dist(lm: list[Any], i: int, j: int) -> float:
        dx = float(lm[i].x - lm[j].x)
        dy = float(lm[i].y - lm[j].y)
        dz = float(lm[i].z - lm[j].z)
        return float(np.sqrt(dx * dx + dy * dy + dz * dz))

    @staticmethod
    def _cosine_distance(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return 1.0 - float(np.dot(vec1, vec2))

    @staticmethod
    def _cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
        return float(np.dot(vec1, vec2))

    def _load_reference_embedding(self) -> np.ndarray | None:
        if not self.embedding_path.exists():
            return None
        try:
            embedding = np.load(self.embedding_path).astype(np.float32)
            embedding /= np.linalg.norm(embedding) + 1e-6
            self.logger.info("Loaded enrolled face profile from %s", self.embedding_path)
            return embedding
        except Exception:
            self.logger.exception("Failed to load face profile from %s", self.embedding_path)
            return None

    def _load_reference_appearance(self) -> np.ndarray | None:
        if not self.appearance_path.exists():
            return None
        try:
            appearance = np.load(self.appearance_path).astype(np.float32)
            appearance /= np.linalg.norm(appearance) + 1e-6
            self.logger.info("Loaded enrolled face appearance profile from %s", self.appearance_path)
            return appearance
        except Exception:
            self.logger.exception("Failed to load face appearance profile from %s", self.appearance_path)
            return None

    def _build_reference_from_image(self) -> np.ndarray | None:
        if self.reference_image_path is None:
            return None
        if not self.reference_image_path.exists():
            self.logger.warning(
                "Configured face reference image was not found: %s",
                self.reference_image_path,
            )
            return None

        frame = cv2.imread(str(self.reference_image_path))
        if frame is None:
            self.logger.warning(
                "Could not read configured face reference image: %s",
                self.reference_image_path,
            )
            return None

        embedding, appearance = self._extract_features(frame)
        if embedding is None or appearance is None:
            self.logger.warning(
                "No usable face detected in configured reference image: %s",
                self.reference_image_path,
            )
            return None

        self._save_reference_embedding(embedding)
        self.reference_appearance = appearance
        self._save_reference_appearance(appearance)
        self.logger.info(
            "Built authorized face profile from reference image: %s",
            self.reference_image_path,
        )
        return embedding

    def _save_reference_embedding(self, embedding: np.ndarray) -> None:
        self.embedding_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.embedding_path, embedding)

    def _save_reference_appearance(self, appearance: np.ndarray) -> None:
        self.appearance_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.appearance_path, appearance)

    def _open_camera(self, camera_index: int) -> cv2.VideoCapture | None:
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            self.logger.error("Unable to open webcam at index %d.", camera_index)
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _draw_enrollment_overlay(self, frame: np.ndarray, sample_count: int) -> None:
        cv2.putText(frame, f"Enrollment: {sample_count}/{self.samples_required}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Look straight at camera. Press Q or Esc to cancel.", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    def _draw_auth_overlay(self, frame: np.ndarray, score: float | None, consecutive: int, remaining_seconds: int) -> None:
        if score is None:
            score_text = "No face detected"
            color = (0, 165, 255)
        else:
            score_text = f"Distance: {score:.4f} (<= {self.match_threshold:.4f})"
            color = (0, 255, 0) if score <= self.match_threshold else (0, 0, 255)

        cv2.putText(frame, f"User: {self.user_name}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, score_text, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"Stable matches: {consecutive}/{self.required_consecutive}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Time left: {max(0, remaining_seconds)}s", (20, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
