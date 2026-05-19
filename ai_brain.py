from __future__ import annotations

from collections import deque
import os
import threading
from typing import Any

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:  # pragma: no cover
    AutoModelForCausalLM = None
    AutoTokenizer = None

try:
    from openai import OpenAI
except Exception:  # pragma: no cover
    OpenAI = None


class AIBrain:
    """AI brain with Amazon Bedrock as the primary provider and local fallback."""

    SYSTEM_PROMPT = (
        "You are JARVIS, an expert multimodal AI assistant. "
        "Be precise, practical, and concise. "
        "Give direct answers and keep actions safe."
    )

    def __init__(self, config: dict[str, Any], logger) -> None:
        self.logger = logger
        ai_cfg = config.get("ai", {})

        self.provider = str(ai_cfg.get("provider", "aws_bedrock")).lower()

        self.bedrock_region = str(ai_cfg.get("bedrock_region", "ap-south-1")).strip()
        self.bedrock_model = str(ai_cfg.get("bedrock_model", "deepseek.v3.2")).strip()
        self.bedrock_api_key_env = str(
            ai_cfg.get("bedrock_api_key_env", "AWS_BEARER_TOKEN_BEDROCK")
        ).strip()
        self.bedrock_base_url = str(ai_cfg.get("bedrock_base_url", "")).strip()
        self.bedrock_client = None

        self.local_model_name = str(
            ai_cfg.get("local_model_name", "Qwen/Qwen2.5-1.5B-Instruct")
        )
        self.max_context_turns = int(ai_cfg.get("max_context_turns", 6))
        self.max_new_tokens = int(ai_cfg.get("max_new_tokens", 180))
        self.temperature = float(ai_cfg.get("temperature", 0.35))
        self.top_p = float(ai_cfg.get("top_p", 0.9))
        self.repetition_penalty = float(ai_cfg.get("repetition_penalty", 1.08))

        if torch is not None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = "cpu"

        self.tokenizer = None
        self.model = None
        self._local_loaded = False
        self._lock = threading.Lock()
        self._history: deque[tuple[str, str]] = deque(maxlen=self.max_context_turns)

    def load_model(self) -> bool:
        if self.provider == "aws_bedrock":
            return self._init_bedrock_client()
        return self._load_local_model()

    def generate_response(self, user_text: str) -> str:
        prompt = user_text.strip()
        if not prompt:
            return "I did not catch that. Please repeat."

        with self._lock:
            if self.provider == "aws_bedrock" and self._init_bedrock_client():
                response = self._generate_bedrock(prompt)
                if response:
                    self._history.append((prompt, response))
                    return response
                self.logger.warning("Amazon Bedrock response failed, falling back to local model.")

            if self._load_local_model():
                response = self._generate_local(prompt)
                if response:
                    self._history.append((prompt, response))
                    return response

            return self._fallback_response(prompt)

    def _init_bedrock_client(self) -> bool:
        if self.bedrock_client is not None:
            return True
        if OpenAI is None:
            self.logger.exception("OpenAI SDK missing. Install the 'openai' package for Bedrock.")
            return False

        api_key = os.getenv(self.bedrock_api_key_env, "").strip()
        if not api_key:
            self.logger.warning(
                "Bedrock API key environment variable '%s' is not set.",
                self.bedrock_api_key_env,
            )
            return False

        base_url = self.bedrock_base_url or (
            f"https://bedrock-mantle.{self.bedrock_region}.api.aws/v1"
        )

        try:
            self.bedrock_client = OpenAI(api_key=api_key, base_url=base_url)
            self.logger.info(
                "Amazon Bedrock provider enabled (region=%s, model=%s).",
                self.bedrock_region,
                self.bedrock_model,
            )
            return True
        except Exception:
            self.logger.exception("Failed to initialize Amazon Bedrock client.")
            self.bedrock_client = None
            return False

    def _generate_bedrock(self, prompt: str) -> str | None:
        assert self.bedrock_client is not None
        try:
            messages: list[dict[str, str]] = [{"role": "system", "content": self.SYSTEM_PROMPT}]
            for old_user, old_assistant in self._history:
                messages.append({"role": "user", "content": old_user})
                messages.append({"role": "assistant", "content": old_assistant})
            messages.append({"role": "user", "content": prompt})

            completion = self.bedrock_client.chat.completions.create(
                model=self.bedrock_model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_new_tokens,
                top_p=self.top_p,
            )
            text = completion.choices[0].message.content
            if not text:
                return None
            return text.strip()
        except Exception:
            self.logger.exception("Amazon Bedrock generation failed.")
            return None

    def _load_local_model(self) -> bool:
        if self._local_loaded:
            return True
        if torch is None or AutoTokenizer is None or AutoModelForCausalLM is None:
            self.logger.warning(
                "Local fallback unavailable because torch/transformers could not be imported."
            )
            return False
        try:
            self.logger.info("Loading local AI model: %s", self.local_model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(self.local_model_name, use_fast=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.local_model_name,
                torch_dtype=torch.float32,
            )
            self.model.to(self.device)
            self.model.eval()
            self._local_loaded = True
            self.logger.info("Local AI model loaded on %s.", self.device)
            return True
        except Exception:
            self.logger.exception("Local model load failed.")
            self._local_loaded = False
            return False

    def _generate_local(self, prompt: str) -> str | None:
        assert self.tokenizer is not None
        assert self.model is not None
        assert torch is not None

        try:
            messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
            for old_user, old_assistant in self._history:
                messages.append({"role": "user", "content": old_user})
                messages.append({"role": "assistant", "content": old_assistant})
            messages.append({"role": "user", "content": prompt})

            if hasattr(self.tokenizer, "apply_chat_template"):
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                text = self._messages_to_plain_prompt(messages)

            model_inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repetition_penalty=self.repetition_penalty,
                    no_repeat_ngram_size=3,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            generated = output_ids[0][model_inputs["input_ids"].shape[-1] :]
            response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
            return response if response else None
        except Exception:
            self.logger.exception("Local generation failed.")
            return None

    def _messages_to_plain_prompt(self, messages: list[dict[str, str]]) -> str:
        lines = []
        for msg in messages:
            lines.append(f"{msg['role'].upper()}: {msg['content']}")
        lines.append("ASSISTANT:")
        return "\n".join(lines)

    def _fallback_response(self, text: str) -> str:
        lowered = text.lower()
        if "hello" in lowered or "hi" in lowered:
            return "Hello. I am online and ready."
        if "how are you" in lowered:
            return "Fully operational and ready."
        if "your name" in lowered:
            return "I am JARVIS."
        return "I heard you. Please ask in a more specific way and I will give a direct answer."
