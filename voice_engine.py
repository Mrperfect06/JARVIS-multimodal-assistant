from __future__ import annotations

import queue
import subprocess
import threading
import time
from typing import Any, Callable

import numpy as np
import pyttsx3
import speech_recognition as sr

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover
    WhisperModel = None


class VoiceEngine:
    """Handles STT and TTS in background threads."""

    def __init__(self, config: dict[str, Any], logger) -> None:
        self.logger = logger
        voice_cfg = config.get("voice", {})

        self.enabled = bool(voice_cfg.get("enabled", True))
        self.wake_word_required = bool(voice_cfg.get("wake_word_required", False))
        self.wake_word = str(voice_cfg.get("wake_word", "jarvis")).strip().lower()
        self.timeout = float(voice_cfg.get("timeout", 4))
        self.phrase_time_limit = float(voice_cfg.get("phrase_time_limit", 7))
        self.listen_interval = float(voice_cfg.get("listen_interval", 0.05))
        self.microphone_index = voice_cfg.get("microphone_index", None)
        self.mic_retry_seconds = float(voice_cfg.get("mic_retry_seconds", 3.0))
        self.min_rms_energy = float(voice_cfg.get("min_rms_energy", 0.007))
        self.tts_backend = str(voice_cfg.get("tts_backend", "sapi")).lower()

        self.stt_backend = str(voice_cfg.get("stt_backend", "faster_whisper")).lower()
        self.stt_language = str(voice_cfg.get("stt_language", "auto")).strip().lower()
        self.google_language = str(voice_cfg.get("google_language", "en-IN")).strip()
        self.whisper_model_name = str(
            voice_cfg.get("faster_whisper_model", "small")
        ).strip()
        self.whisper_compute_type = str(
            voice_cfg.get("faster_whisper_compute_type", "int8")
        ).strip()
        self.whisper_beam_size = int(voice_cfg.get("faster_whisper_beam_size", 1))
        self.whisper_vad_filter = bool(voice_cfg.get("faster_whisper_vad_filter", True))
        self.whisper_model = None
        self._whisper_lock = threading.Lock()

        self.recognizer = sr.Recognizer()
        self.recognizer.energy_threshold = int(voice_cfg.get("energy_threshold", 300))
        self.recognizer.pause_threshold = float(voice_cfg.get("pause_threshold", 0.8))
        self.recognizer.dynamic_energy_threshold = bool(
            voice_cfg.get("dynamic_energy_threshold", True)
        )

        self.microphone: sr.Microphone | None = None
        self._audio_backend = "none"
        self._sd_device_index: int | None = None
        self._sd_samplerate = int(voice_cfg.get("sounddevice_samplerate", 16000))
        self._sounddevice_block_seconds = float(
            voice_cfg.get("sounddevice_block_seconds", 4.0)
        )
        self._last_mic_probe_at = 0.0
        self._last_low_energy_log_at = 0.0

        try:
            if self.tts_backend == "pyttsx3":
                self.tts_engine = pyttsx3.init()
                self.tts_engine.setProperty("rate", int(voice_cfg.get("tts_rate", 180)))
                self.tts_engine.setProperty("volume", float(voice_cfg.get("tts_volume", 1.0)))
            else:
                self.tts_engine = None
        except Exception:
            self.logger.exception("pyttsx3 initialization failed.")
            self.tts_engine = None
            self.tts_backend = "sapi"

        self._stop_event = threading.Event()
        self._active_event = threading.Event()
        if self.enabled:
            self._active_event.set()

        self._listen_thread: threading.Thread | None = None
        self._tts_thread: threading.Thread | None = None
        self._tts_queue: queue.Queue[str | None] = queue.Queue()

    def start(self, callback: Callable[[str], None]) -> bool:
        if self._listen_thread and self._listen_thread.is_alive():
            return True

        if not self._init_audio_input():
            self.logger.warning(
                "No usable microphone input found yet. Voice listener will retry in background."
            )

        self._stop_event.clear()
        self._listen_thread = threading.Thread(
            target=self._listen_loop,
            args=(callback,),
            name="VoiceListener",
            daemon=True,
        )
        self._listen_thread.start()

        self._tts_thread = threading.Thread(
            target=self._tts_loop,
            name="VoiceTTS",
            daemon=True,
        )
        self._tts_thread.start()

        self.logger.info(
            "Voice engine started (mic_backend=%s, stt_backend=%s, tts_backend=%s).",
            self._audio_backend,
            self.stt_backend,
            self.tts_backend,
        )
        return True

    def stop(self) -> None:
        self._stop_event.set()
        self._tts_queue.put(None)

        if self._listen_thread and self._listen_thread.is_alive():
            self._listen_thread.join(timeout=2.0)
        if self._tts_thread and self._tts_thread.is_alive():
            self._tts_thread.join(timeout=2.0)

        if self.tts_engine is not None:
            try:
                self.tts_engine.stop()
            except Exception:
                self.logger.exception("Failed to stop TTS engine cleanly.")

        self.logger.info("Voice engine stopped.")

    def set_active(self, active: bool) -> None:
        if active:
            self._active_event.set()
        else:
            self._active_event.clear()

    def is_active(self) -> bool:
        return self._active_event.is_set()

    def speak(self, text: str) -> None:
        if not text:
            return
        self._tts_queue.put(text)

    def _listen_loop(self, callback: Callable[[str], None]) -> None:
        while not self._stop_event.is_set():
            if self._audio_backend == "none" and not self._init_audio_input():
                time.sleep(self.mic_retry_seconds)
                continue

            if self._audio_backend == "pyaudio":
                self._listen_loop_pyaudio(callback)
            elif self._audio_backend == "sounddevice":
                self._listen_loop_sounddevice(callback)
            else:
                time.sleep(self.mic_retry_seconds)

    def _listen_loop_pyaudio(self, callback: Callable[[str], None]) -> None:
        if self.microphone is None:
            self._audio_backend = "none"
            return

        try:
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=1.0)

                while not self._stop_event.is_set() and self._audio_backend == "pyaudio":
                    if not self._active_event.is_set():
                        time.sleep(self.listen_interval)
                        continue

                    try:
                        audio = self.recognizer.listen(
                            source,
                            timeout=self.timeout,
                            phrase_time_limit=self.phrase_time_limit,
                        )
                    except sr.WaitTimeoutError:
                        continue
                    except Exception:
                        self.logger.exception("PyAudio listen failed; switching backend.")
                        self.microphone = None
                        self._audio_backend = "none"
                        break

                    self._handle_audio(audio=audio, callback=callback)
        except Exception:
            self.logger.exception("PyAudio loop failed; switching backend.")
            self.microphone = None
            self._audio_backend = "none"

    def _listen_loop_sounddevice(self, callback: Callable[[str], None]) -> None:
        if sd is None:
            self._audio_backend = "none"
            return

        while not self._stop_event.is_set() and self._audio_backend == "sounddevice":
            if not self._active_event.is_set():
                time.sleep(self.listen_interval)
                continue

            try:
                block_seconds = min(self.phrase_time_limit, self._sounddevice_block_seconds)
                frames = max(1, int(self._sd_samplerate * block_seconds))
                recording = sd.rec(
                    frames,
                    samplerate=self._sd_samplerate,
                    channels=1,
                    dtype="float32",
                    device=self._sd_device_index,
                    blocking=True,
                )
                rms = float(np.sqrt(np.mean(np.square(recording))))
                if rms < self.min_rms_energy:
                    now = time.time()
                    if now - self._last_low_energy_log_at > 5.0:
                        self.logger.info(
                            "Skipping low-energy audio chunk (rms=%.5f, threshold=%.5f, device=%s).",
                            rms,
                            self.min_rms_energy,
                            self._sd_device_index,
                        )
                        self._last_low_energy_log_at = now
                    continue

                mono_audio = recording.reshape(-1).astype(np.float32)
                self._handle_audio(
                    callback=callback,
                    pcm_audio=mono_audio,
                    sample_rate=self._sd_samplerate,
                )
            except Exception:
                self.logger.exception("Sounddevice listen failed; reinitializing input backend.")
                self._audio_backend = "none"
                break

    def _handle_audio(
        self,
        callback: Callable[[str], None],
        *,
        audio: sr.AudioData | None = None,
        pcm_audio: np.ndarray | None = None,
        sample_rate: int | None = None,
    ) -> None:
        text = self._transcribe(audio=audio, pcm_audio=pcm_audio, sample_rate=sample_rate)
        if not text:
            return

        processed = self._process_wake_word(text)
        if not processed:
            return

        self.logger.info("Recognized voice command: %s", processed)
        threading.Thread(
            target=callback,
            args=(processed,),
            daemon=True,
            name="VoiceCommandHandler",
        ).start()

    def _transcribe(
        self,
        *,
        audio: sr.AudioData | None,
        pcm_audio: np.ndarray | None,
        sample_rate: int | None,
    ) -> str | None:
        if self.stt_backend == "faster_whisper":
            text = self._transcribe_with_whisper(audio=audio, pcm_audio=pcm_audio, sample_rate=sample_rate)
            if text:
                return text
            self.logger.info("faster-whisper returned no text. Falling back to Google STT.")

        return self._transcribe_with_google(audio=audio, pcm_audio=pcm_audio, sample_rate=sample_rate)

    def _transcribe_with_google(
        self,
        *,
        audio: sr.AudioData | None,
        pcm_audio: np.ndarray | None,
        sample_rate: int | None,
    ) -> str | None:
        try:
            if audio is None:
                if pcm_audio is None or sample_rate is None:
                    return None
                int16_audio = np.clip(pcm_audio * 32767.0, -32768, 32767).astype(np.int16)
                audio = sr.AudioData(int16_audio.tobytes(), sample_rate, 2)

            text = self.recognizer.recognize_google(
                audio,
                language=self.google_language,
            ).strip()
            return text or None
        except sr.UnknownValueError:
            return None
        except sr.RequestError:
            self.logger.warning("SpeechRecognition request failed. Check internet connectivity.")
            time.sleep(1.0)
            return None
        except Exception:
            self.logger.exception("Unexpected Google speech recognition failure.")
            return None

    def _transcribe_with_whisper(
        self,
        *,
        audio: sr.AudioData | None,
        pcm_audio: np.ndarray | None,
        sample_rate: int | None,
    ) -> str | None:
        model = self._ensure_whisper_model()
        if model is None:
            return None

        if pcm_audio is None:
            if audio is None:
                return None
            raw = np.frombuffer(audio.get_raw_data(), dtype=np.int16).astype(np.float32)
            pcm_audio = raw / 32768.0
            sample_rate = audio.sample_rate

        if sample_rate is None:
            return None

        try:
            language = None if self.stt_language in {"", "auto"} else self.stt_language
            segments, _info = model.transcribe(
                pcm_audio,
                language=language,
                beam_size=max(1, self.whisper_beam_size),
                vad_filter=self.whisper_vad_filter,
            )
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return text or None
        except Exception:
            self.logger.exception("faster-whisper transcription failed.")
            return None

    def _ensure_whisper_model(self):
        if self.whisper_model is not None:
            return self.whisper_model
        if WhisperModel is None:
            self.logger.warning(
                "faster-whisper is not installed. Falling back to Google STT."
            )
            return None

        with self._whisper_lock:
            if self.whisper_model is not None:
                return self.whisper_model
            try:
                self.logger.info(
                    "Loading faster-whisper model '%s' (compute_type=%s).",
                    self.whisper_model_name,
                    self.whisper_compute_type,
                )
                self.whisper_model = WhisperModel(
                    self.whisper_model_name,
                    device="cpu",
                    compute_type=self.whisper_compute_type,
                )
                return self.whisper_model
            except Exception:
                self.logger.exception("Failed to initialize faster-whisper.")
                return None

    def _process_wake_word(self, text: str) -> str | None:
        if not text:
            return None
        if not self.wake_word_required:
            return text

        lowered = text.lower()
        wake_index = lowered.find(self.wake_word)
        if wake_index < 0:
            return None

        command = text[wake_index + len(self.wake_word) :].strip(" ,.:;")
        return command if command else None

    def _tts_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                text = self._tts_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if text is None:
                break

            spoke = False
            if self.tts_backend == "pyttsx3" and self.tts_engine is not None:
                try:
                    self.tts_engine.say(text)
                    self.tts_engine.runAndWait()
                    spoke = True
                except Exception:
                    self.logger.exception("pyttsx3 TTS failed, trying Windows SAPI fallback.")

            if not spoke:
                self._speak_with_windows_sapi(text)

    def _init_audio_input(self) -> bool:
        now = time.time()
        if now - self._last_mic_probe_at < 0.8:
            return self._audio_backend != "none"
        self._last_mic_probe_at = now

        if self._init_pyaudio_input():
            return True
        if self._init_sounddevice_input():
            return True

        self._audio_backend = "none"
        return False

    def _init_pyaudio_input(self) -> bool:
        try:
            mic_names = sr.Microphone.list_microphone_names()
        except Exception:
            mic_names = []

        if not mic_names:
            return False

        candidate_indices: list[int] = []
        if self.microphone_index is not None:
            try:
                candidate_indices.append(int(self.microphone_index))
            except (TypeError, ValueError):
                self.logger.warning("Invalid microphone_index in config: %s", self.microphone_index)
        candidate_indices.extend(
            idx for idx in range(len(mic_names)) if idx not in candidate_indices
        )

        for idx in candidate_indices:
            try:
                self.microphone = sr.Microphone(device_index=idx)
                self._audio_backend = "pyaudio"
                self.logger.info("Using PyAudio microphone index %d: %s", idx, mic_names[idx])
                return True
            except Exception:
                continue
        return False

    def _init_sounddevice_input(self) -> bool:
        if sd is None:
            return False
        try:
            devices = sd.query_devices()
            if not devices:
                return False

            candidate_indices: list[int] = []
            if self.microphone_index is not None:
                try:
                    candidate_indices.append(int(self.microphone_index))
                except (TypeError, ValueError):
                    pass
            else:
                default_device = sd.default.device
                if isinstance(default_device, (list, tuple)) and default_device:
                    default_input_idx = default_device[0]
                else:
                    default_input_idx = default_device
                if isinstance(default_input_idx, int) and default_input_idx >= 0:
                    candidate_indices.append(default_input_idx)
            candidate_indices.extend(
                idx for idx in range(len(devices)) if idx not in candidate_indices
            )

            for idx in candidate_indices:
                max_in = int(devices[idx].get("max_input_channels", 0))
                if max_in <= 0:
                    continue
                default_sr = devices[idx].get("default_samplerate")
                if default_sr:
                    self._sd_samplerate = int(default_sr)
                self._sd_device_index = idx
                self._audio_backend = "sounddevice"
                self.logger.info(
                    "Using sounddevice input index %d: %s (samplerate=%d, channels=%d)",
                    idx,
                    devices[idx]["name"],
                    self._sd_samplerate,
                    max_in,
                )
                return True
        except Exception:
            self.logger.exception("Sounddevice input initialization failed.")
        return False

    def _speak_with_windows_sapi(self, text: str) -> None:
        escaped = text.replace("'", "''")
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"$s.Speak('{escaped}')"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self.logger.exception("Windows SAPI fallback TTS failed.")
