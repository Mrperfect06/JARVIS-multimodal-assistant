from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import subprocess
from typing import Any, Callable

from jarvis.hand_gesture import GestureType

try:
    import pyautogui

    pyautogui.FAILSAFE = False
except Exception:  # pragma: no cover
    pyautogui = None


@dataclass
class ActionResult:
    handled: bool
    response: str = ""
    shutdown: bool = False
    voice_mode: bool | None = None


class ActionEngine:
    """Maps gestures and voice commands to concrete system actions."""

    DEFAULT_GESTURE_ACTIONS = {
        "OPEN_PALM": ["voice_on"],
        "FIST": ["voice_off"],
        "POINT": ["left_click"],
        "TWO_FINGERS": ["scroll_down"],
        "WAVE": ["close_window"],
    }

    def __init__(self, config: dict[str, Any], logger) -> None:
        self.logger = logger
        action_cfg = config.get("actions", {})
        self.app_commands: dict[str, str] = action_cfg.get("app_commands", {})
        self.scroll_amount = int(action_cfg.get("scroll_amount", -350))
        mouse_cfg = action_cfg.get("mouse_control", {})
        self.mouse_smoothing = float(mouse_cfg.get("smoothing", 0.45))
        self.mouse_margin = float(mouse_cfg.get("margin", 0.06))
        self.mouse_invert_y = bool(mouse_cfg.get("invert_y", False))
        self._last_mouse_target: tuple[float, float] | None = None
        self.gesture_actions: dict[str, list[str]] = {
            key: [str(v) for v in values]
            for key, values in action_cfg.get("gesture_actions", self.DEFAULT_GESTURE_ACTIONS).items()
            if isinstance(values, list)
        }

        voice_keywords = action_cfg.get("voice_keywords", {})
        self.exit_keywords = {
            keyword.lower().strip()
            for keyword in voice_keywords.get(
                "exit", ["shutdown jarvis", "quit", "exit", "goodbye"]
            )
        }
        self.help_keywords = {
            keyword.lower().strip()
            for keyword in voice_keywords.get("help", ["help", "commands"])
        }

    def handle_gesture(
        self,
        gesture: GestureType,
        set_voice_mode: Callable[[bool], None],
    ) -> str | None:
        action_names = self.gesture_actions.get(gesture.value, [])
        if not action_names:
            return None

        outputs: list[str] = []
        for action_name in action_names:
            result = self._execute_gesture_action(action_name, set_voice_mode)
            if result:
                outputs.append(result)

        if not outputs:
            return None
        return " | ".join(outputs)

    def _execute_gesture_action(
        self,
        action_name: str,
        set_voice_mode: Callable[[bool], None],
    ) -> str | None:
        if action_name == "voice_on":
            set_voice_mode(True)
            return "voice on"
        if action_name == "voice_off":
            set_voice_mode(False)
            return "voice off"

        if pyautogui is None:
            self.logger.warning("Gesture action '%s' ignored: pyautogui not available.", action_name)
            return "pyautogui unavailable"

        if action_name == "left_click":
            pyautogui.click()
            return "click"
        if action_name == "double_click":
            pyautogui.doubleClick()
            return "double click"
        if action_name == "right_click":
            pyautogui.rightClick()
            return "right click"
        if action_name == "scroll_down":
            pyautogui.scroll(self.scroll_amount)
            return "scroll down"
        if action_name == "scroll_up":
            pyautogui.scroll(abs(self.scroll_amount))
            return "scroll up"
        if action_name == "close_window":
            pyautogui.hotkey("alt", "f4")
            return "close window"
        if action_name == "reopen_closed":
            pyautogui.hotkey("ctrl", "shift", "t")
            return "reopen closed"
        if action_name == "next_tab":
            pyautogui.hotkey("ctrl", "tab")
            return "next tab"
        if action_name == "previous_tab":
            pyautogui.hotkey("ctrl", "shift", "tab")
            return "previous tab"
        if action_name == "show_desktop":
            pyautogui.hotkey("win", "d")
            return "show desktop"
        if action_name == "switch_app":
            pyautogui.hotkey("alt", "tab")
            return "switch app"

        self.logger.warning("Unknown gesture action configured: %s", action_name)
        return None

    def move_mouse_with_finger(self, pointer: tuple[float, float]) -> bool:
        if pyautogui is None:
            return False

        x_norm, y_norm = pointer
        x_norm = min(1.0, max(0.0, x_norm))
        y_norm = min(1.0, max(0.0, y_norm))

        margin = min(0.25, max(0.0, self.mouse_margin))
        width, height = pyautogui.size()

        usable_x = min(1.0, max(0.0, (x_norm - margin) / max(1e-6, 1.0 - 2.0 * margin)))
        usable_y = min(1.0, max(0.0, (y_norm - margin) / max(1e-6, 1.0 - 2.0 * margin)))
        if self.mouse_invert_y:
            usable_y = 1.0 - usable_y

        target_x = usable_x * (width - 1)
        target_y = usable_y * (height - 1)

        if self._last_mouse_target is None:
            smooth_x, smooth_y = target_x, target_y
        else:
            alpha = min(0.95, max(0.05, self.mouse_smoothing))
            prev_x, prev_y = self._last_mouse_target
            smooth_x = (1.0 - alpha) * prev_x + alpha * target_x
            smooth_y = (1.0 - alpha) * prev_y + alpha * target_y

        self._last_mouse_target = (smooth_x, smooth_y)
        pyautogui.moveTo(int(smooth_x), int(smooth_y), duration=0)
        return True

    def reset_mouse_tracking(self) -> None:
        self._last_mouse_target = None

    def handle_voice_command(self, command: str) -> ActionResult:
        normalized = command.lower().strip()
        if not normalized:
            return ActionResult(handled=True, response="I did not hear a clear command.")

        if normalized in self.exit_keywords:
            return ActionResult(
                handled=True,
                response="Shutting down. Goodbye.",
                shutdown=True,
            )

        if normalized in self.help_keywords:
            return ActionResult(
                handled=True,
                response=(
                    "You can say commands like: open notepad, open calculator, "
                    "activate voice mode, deactivate voice mode, what time is it, and exit."
                ),
            )

        if normalized in {"activate voice mode", "voice mode on", "enable voice mode"}:
            return ActionResult(
                handled=True, response="Voice mode activated.", voice_mode=True
            )

        if normalized in {"deactivate voice mode", "voice mode off", "disable voice mode"}:
            return ActionResult(
                handled=True, response="Voice mode deactivated.", voice_mode=False
            )

        if normalized.startswith("open ") or normalized.startswith("launch "):
            app_name = normalized.split(" ", 1)[1].strip()
            return self._open_app(app_name)

        if normalized.startswith("print "):
            payload = command.split(" ", 1)[1].strip()
            print(f"[JARVIS PRINT] {payload}")
            return ActionResult(handled=True, response=f"Printed: {payload}")

        if "time" in normalized:
            now = datetime.now().strftime("%I:%M %p")
            return ActionResult(handled=True, response=f"The current time is {now}.")

        if "date" in normalized:
            today = datetime.now().strftime("%A, %d %B %Y")
            return ActionResult(handled=True, response=f"Today is {today}.")

        return ActionResult(handled=False)

    def _open_app(self, requested_app: str) -> ActionResult:
        if not requested_app:
            return ActionResult(handled=True, response="Please specify an app to open.")

        requested_app = requested_app.lower().strip()
        selected_command = None
        selected_name = None

        for app_name, command in self.app_commands.items():
            key = app_name.lower().strip()
            if requested_app == key or requested_app in key or key in requested_app:
                selected_command = command
                selected_name = app_name
                break

        if selected_command is None:
            return ActionResult(
                handled=True,
                response=f"No configured app found for '{requested_app}'. Update config.json actions.app_commands.",
            )

        try:
            subprocess.Popen(selected_command, shell=True)
            self.logger.info("Opened app '%s' with command: %s", selected_name, selected_command)
            return ActionResult(handled=True, response=f"Opening {selected_name}.")
        except Exception:
            self.logger.exception("Failed to open app '%s'.", selected_name)
            return ActionResult(
                handled=True,
                response=f"I could not open {selected_name}. Check your app command configuration.",
            )
