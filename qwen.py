"""Settings and access to Qwen.

Default: Qwen runs on your own machine through Hugging Face libraries.
Optional: Alibaba Cloud Model Studio (DashScope), a hosted API.
Only this file knows which one you are using.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

PROVIDERS = {
    "huggingface": {
        "chat_model": "Qwen/Qwen3-4B",
        "embed_model": "Qwen/Qwen3-Embedding-0.6B",
    },
    "dashscope": {
        "chat_model": "qwen-plus",
        "embed_model": "text-embedding-v4",
    },
}
DASHSCOPE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

MAX_NEW_TOKENS = 512  # answers here are short
EMBED_BATCH = 8       # small enough for laptops; within DashScope's limit of 10

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
SPECIAL_TOKEN = re.compile(r"<\|[^|<>]*\|>")  # e.g. <|im_end|>


def load_env_file(path: Path = Path(__file__).with_name(".env")) -> None:
    """Read NAME=value lines from .env. Variables already set in the terminal win."""
    if not path.is_file():
        return
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"Save the {path.name} file as UTF-8 text.") from error
    for line in text.splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip()
        if not separator or not name or name.startswith("#"):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value)[0]  # drop a trailing comment
        os.environ.setdefault(name, value)


@dataclass
class Settings:
    provider: str
    chat_model: str   # Hugging Face model id or local folder (or DashScope name)
    embed_model: str
    base_url: str = ""  # DashScope only
    api_key: str = ""   # DashScope only

    @classmethod
    def from_env(cls) -> "Settings":
        provider = os.getenv("LLM_PROVIDER", "huggingface").lower()
        if provider not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}")
        defaults = PROVIDERS[provider]
        settings = cls(
            provider=provider,
            chat_model=os.getenv("QWEN_CHAT_MODEL") or defaults["chat_model"],
            embed_model=os.getenv("QWEN_EMBED_MODEL") or defaults["embed_model"],
        )
        if provider == "dashscope":
            settings.base_url = os.getenv("QWEN_BASE_URL") or DASHSCOPE_URL
            settings.api_key = os.getenv("DASHSCOPE_API_KEY", "")
            if not settings.api_key:
                raise ValueError("Set the DASHSCOPE_API_KEY environment variable.")
        return settings


def parse_reply(text: str) -> SimpleNamespace:
    """Turn raw Qwen output into .content and .tool_calls.

    Qwen3 and Qwen2.5 request a tool like this:
        <tool_call>
        {"name": "search", "arguments": {"query": "..."}}
        </tool_call>
    """
    text = SPECIAL_TOKEN.sub("", text)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

    calls = []
    for number, body in enumerate(TOOL_CALL.findall(text), start=1):
        try:
            data = json.loads(body)
            name, arguments = str(data["name"]), json.dumps(data.get("arguments", {}))
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
            # Garbled request: the agent will search with the user's own question.
            name, arguments = "search", "{}"
        calls.append(SimpleNamespace(
            id=f"call_{number}",
            function=SimpleNamespace(name=name, arguments=arguments)))

    return SimpleNamespace(content=TOOL_CALL.sub("", text).strip(),
                           tool_calls=calls or None)


def to_template_messages(messages: list) -> list:
    """Qwen's chat template wants tool arguments as objects, not JSON text."""
    converted = []
    for message in messages:
        if message.get("tool_calls"):
            calls = [
                {"type": "function", "function": {
                    "name": c["function"]["name"],
                    "arguments": json.loads(c["function"]["arguments"])}}
                for c in message["tool_calls"]
            ]
            message = {**message, "tool_calls": calls}
        converted.append(message)
    return converted


def best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


class Qwen:
    """Models are loaded on first use, so ingest and search skip the chat model."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._tokenizer = None
        self._embedder = None
        self._client = None
        self._counter = None

    def load(self) -> None:
        """Load local models now, so the first question isn't slowed by it."""
        if self.settings.provider == "huggingface":
            self._embed_local(["warm up"], is_query=True)
            if self._model is None:
                self._load_chat_model()

    def release_chat_model(self) -> None:
        """Free the local chat model's memory, e.g. before loading another model."""
        self._model = self._tokenizer = None

    def chat(self, messages: list, tools: list | None = None):
        """Return the assistant message (may contain tool calls)."""
        if self.settings.provider == "dashscope":
            return self._chat_api(messages, tools)
        return self._chat_local(messages, tools)

    def embed(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        if self.settings.provider == "dashscope":
            return self._embed_api(texts)
        return self._embed_local(texts, is_query)

    @property
    def tokenizer_name(self) -> str:
        """Tokenizer used to measure text length."""
        if self.settings.provider == "huggingface":
            return self.settings.chat_model
        # DashScope models can't be downloaded, so use the local Qwen tokenizer.
        return PROVIDERS["huggingface"]["chat_model"]

    def count_tokens(self, text: str) -> int:
        """Length of text in Qwen tokens. Loads only the tokenizer, not the model."""
        if self._counter is None:
            from transformers import AutoTokenizer

            try:
                self._counter = AutoTokenizer.from_pretrained(self.tokenizer_name)
            except OSError as error:
                raise ValueError(f"Could not load the tokenizer "
                                 f"'{self.tokenizer_name}': {error}") from error
        return len(self._counter.encode(text, add_special_tokens=False))

    # ---------------------------------------------------------- Hugging Face

    def _load_chat_model(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = self.settings.chat_model
        print(f"Loading {name} (the first run downloads it)...",
                  file=sys.stderr, flush=True)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(name)
            model = AutoModelForCausalLM.from_pretrained(name, dtype="auto")
        except OSError as error:
            raise ValueError(f"Could not load '{name}': {error}") from error
        self._model = model.to(best_device()).eval()

    def _chat_local(self, messages: list, tools: list | None):
        import torch

        if self._model is None:
            self._load_chat_model()
        inputs = self._tokenizer.apply_chat_template(
            to_template_messages(messages),
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=False,  # much faster; answers here are short lookups
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)

        pad = self._tokenizer.pad_token_id
        with torch.inference_mode():
            output = self._model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,  # same question, same answer
                temperature=None, top_p=None, top_k=None,
                pad_token_id=self._tokenizer.eos_token_id if pad is None else pad,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return parse_reply(
            self._tokenizer.decode(new_tokens, skip_special_tokens=False))

    def _embed_local(self, texts: list[str], is_query: bool) -> list[list[float]]:
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            name = self.settings.embed_model
            print(f"Loading {name} (the first run downloads it)...",
                  file=sys.stderr, flush=True)
            try:
                self._embedder = SentenceTransformer(name, device=best_device())
            except OSError as error:
                raise ValueError(f"Could not load '{name}': {error}") from error
        # Qwen3 embedding models ship a "query" prompt that improves retrieval.
        options = {}
        if is_query and "query" in (self._embedder.prompts or {}):
            options["prompt_name"] = "query"
        return self._embedder.encode(
            texts, batch_size=EMBED_BATCH, show_progress_bar=False, **options
        ).tolist()

    # ------------------------------------------------------------- DashScope

    def _api(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=self.settings.base_url,
                                  api_key=self.settings.api_key, timeout=300)
        return self._client

    def _chat_api(self, messages: list, tools: list | None):
        import openai

        kwargs = {"tools": tools} if tools else {}
        try:
            response = self._api().chat.completions.create(
                model=self.settings.chat_model,
                messages=messages,
                temperature=0,
                extra_body={"enable_thinking": False},
                **kwargs,
            )
        except openai.OpenAIError as error:
            raise ValueError(f"DashScope request failed: {error}") from error
        return response.choices[0].message

    def _embed_api(self, texts: list[str]) -> list[list[float]]:
        import openai

        vectors: list[list[float]] = []
        try:
            for start in range(0, len(texts), EMBED_BATCH):
                response = self._api().embeddings.create(
                    model=self.settings.embed_model,
                    input=texts[start : start + EMBED_BATCH],
                    encoding_format="float",
                )
                ordered = sorted(response.data, key=lambda d: d.index)
                vectors.extend(d.embedding for d in ordered)
        except openai.OpenAIError as error:
            raise ValueError(f"DashScope request failed: {error}") from error
        return vectors
