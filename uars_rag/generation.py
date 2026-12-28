"""Generators: deterministic extractive stub, optional Hugging Face and API backends."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Sequence

from .text import content_tokens, split_sentences, strip_citations
from .types import GenerationResult, Passage

CITATION_INSTRUCTION = (
    "Answer the question using only the evidence above. Write one to three short "
    "sentences. Place the exact evidence id in square brackets at the end of each "
    "sentence, before the final period. Use one evidence id per bracket, and do not "
    "use placeholder ids. If the evidence is insufficient, say you cannot answer."
)


def format_passages(passages: Sequence[Passage]) -> str:
    if not passages:
        return "(no evidence)"
    lines = []
    for p in passages:
        title = f" {p.title}:" if p.title else ""
        lines.append(f"[{p.id}]{title} {p.text}")
    return "\n".join(lines)


def answer_prompt(question: str, passages: Sequence[Passage]) -> str:
    example_id = passages[0].id if passages else "evidence_id"
    return (
        f"Evidence:\n{format_passages(passages)}\n\n"
        f"Question: {question}\n\n{CITATION_INSTRUCTION} "
        f"Example sentence ending: ... [{example_id}]."
    )


def rewrite_prompt(question: str, claim: str, passages: Sequence[Passage]) -> str:
    return (
        "Rewrite ONLY the claim below so that it is supported by the evidence. "
        "Keep one sentence. Keep the meaning of the question. Do not add facts that "
        "are absent from the evidence. Place the exact supporting evidence id in square "
        "brackets at the end of the sentence, before the final period. If no evidence "
        "supports the claim, return the claim unchanged.\n\n"
        f"Question: {question}\nOriginal claim: {claim}\n\n"
        f"Evidence:\n{format_passages(passages)}\n\nRewritten claim:"
    )


class Generator(ABC):
    @abstractmethod
    def answer(self, question: str, passages: Sequence[Passage]) -> GenerationResult:
        raise NotImplementedError

    @abstractmethod
    def rewrite_claim(self, question: str, claim: str, passages: Sequence[Passage]) -> GenerationResult:
        raise NotImplementedError

    def complete(self, prompt: str, max_new_tokens: int | None = None) -> GenerationResult:
        raise NotImplementedError(f"{type(self).__name__} does not support raw completions.")

    @abstractmethod
    def describe(self) -> str:
        raise NotImplementedError


class ExtractiveGenerator(Generator):
    """Offline, deterministic generator that copies one evidence sentence.

    This is a functional stub for smoke tests. It is not an LLM, produces zero
    token counts, and its cost numbers are not publishable.
    """

    def _pick(self, query: str, passages: Sequence[Passage]) -> tuple[str, Passage] | None:
        q = set(content_tokens(query))
        if not q:
            return None
        best: tuple[float, int, int, str, Passage] | None = None
        for p_idx, passage in enumerate(passages):
            for s_idx, (sentence, _start, _end) in enumerate(split_sentences(passage.text)):
                d = set(content_tokens(sentence))
                overlap = len(q & d)
                if overlap == 0:
                    continue
                score = overlap / len(q) + 0.01 * overlap
                candidate = (-score, p_idx, s_idx, sentence, passage)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        if best is None:
            return None
        return best[3], best[4]

    @staticmethod
    def _with_citation(sentence: str, passage_id: str) -> str:
        sentence = sentence.strip()
        if sentence and sentence[-1] in ".!?":
            return f"{sentence[:-1]} [{passage_id}]{sentence[-1]}"
        return f"{sentence} [{passage_id}]"

    def answer(self, question: str, passages: Sequence[Passage]) -> GenerationResult:
        start = time.perf_counter()
        picked = self._pick(question, passages)
        if picked is None:
            text = "I do not have enough evidence to answer."
        else:
            sentence, passage = picked
            text = self._with_citation(sentence, passage.id)
        return GenerationResult(
            text=text,
            llm_calls=1,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def rewrite_claim(self, question: str, claim: str, passages: Sequence[Passage]) -> GenerationResult:
        start = time.perf_counter()
        query = f"{strip_citations(claim)} {question}"
        picked = self._pick(query, passages)
        if picked is None:
            text = claim
        else:
            sentence, passage = picked
            text = self._with_citation(sentence, passage.id)
        return GenerationResult(
            text=text,
            llm_calls=1,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    def describe(self) -> str:
        return "extractive:best-sentence"


class PromptGenerator(Generator):
    """Base class for instruction-following LLM backends."""

    def __init__(self, max_new_tokens: int = 512, temperature: float = 0.0) -> None:
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    @abstractmethod
    def _complete(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
    ) -> GenerationResult:
        raise NotImplementedError

    def complete(self, prompt: str, max_new_tokens: int | None = None) -> GenerationResult:
        return self._complete(prompt, max_new_tokens or self.max_new_tokens, self.temperature)

    def answer(self, question: str, passages: Sequence[Passage]) -> GenerationResult:
        return self._complete(answer_prompt(question, passages), self.max_new_tokens, self.temperature)

    def rewrite_claim(self, question: str, claim: str, passages: Sequence[Passage]) -> GenerationResult:
        prompt = rewrite_prompt(question, claim, passages)
        result = self._complete(prompt, min(self.max_new_tokens, 256), self.temperature)
        text = " ".join(result.text.strip().split())
        result.text = text or claim
        return result


class HFGenerator(PromptGenerator):
    """Local Hugging Face causal LM generator (requires optional `hf` extras)."""

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        load_in_4bit: bool = False,
    ) -> None:
        super().__init__(max_new_tokens=max_new_tokens, temperature=temperature)
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("HF backend needs torch and transformers: pip install -e '.[hf]'") from exc
        self._torch = torch
        if not torch.cuda.is_available():
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))
        self.model_id = model_id
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        kwargs: dict[str, Any] = {"dtype": "auto", "low_cpu_mem_usage": True}
        if load_in_4bit:
            kwargs["load_in_4bit"] = True
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        # On CPU, avoid device_map="auto": accelerate can offload layers to disk
        # when RAM is tight, which makes generation extremely slow.
        if not torch.cuda.is_available():
            self.model.to("cpu")

    def describe(self) -> str:
        return f"hf:{self.model_id}:t={self.temperature}:n={self.max_new_tokens}"

    def _complete(self, prompt: str, max_new_tokens: int, temperature: float) -> GenerationResult:
        torch = self._torch
        start = time.perf_counter()
        messages = [{"role": "user", "content": prompt}]
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            text = prompt
        encoded = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if temperature > 0:
            torch.manual_seed(0)
            gen_kwargs.update({"do_sample": True, "temperature": temperature})
        else:
            gen_kwargs["do_sample"] = False
        with torch.no_grad():
            output = self.model.generate(**encoded, **gen_kwargs)
        new_tokens = output[0][encoded["input_ids"].shape[1]:]
        reply = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return GenerationResult(
            text=reply,
            llm_calls=1,
            prompt_tokens=int(encoded["input_ids"].shape[1]),
            completion_tokens=int(new_tokens.shape[0]),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


class LlamaCppGenerator(PromptGenerator):
    """Local GGUF generator backed by llama-cpp-python (CPU-friendly)."""

    def __init__(
        self,
        model_path: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        n_ctx: int = 4096,
        n_threads: int | None = None,
    ) -> None:
        super().__init__(max_new_tokens=max_new_tokens, temperature=temperature)
        try:
            from llama_cpp import Llama
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "llama_cpp backend needs llama-cpp-python: pip install llama-cpp-python"
            ) from exc
        self.model_id = model_path
        # One thread per physical core is faster than SMT on CPU-only hosts.
        threads = n_threads or max(1, (os.cpu_count() or 2) // 2)
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=threads,
            n_threads_batch=threads,
            chat_format="chatml",
            seed=13,
            verbose=False,
        )

    def describe(self) -> str:
        return f"llama_cpp:{self.model_id}:t={self.temperature}:n={self.max_new_tokens}"

    def _complete(self, prompt: str, max_new_tokens: int, temperature: float) -> GenerationResult:
        start = time.perf_counter()
        try:
            response = self._llm.create_chat_completion(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_new_tokens,
                temperature=temperature,
                seed=13,
            )
        except Exception as exc:
            raise RuntimeError(f"llama_cpp generation failed: {exc}") from exc
        choices = response.get("choices") or []
        message = (choices[0].get("message") if choices else {}) or {}
        text = str(message.get("content") or "").strip()
        usage = response.get("usage") or {}
        return GenerationResult(
            text=text,
            llm_calls=1,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


class OpenAICompatibleGenerator(PromptGenerator):
    """Chat-completions backend for OpenAI-compatible HTTP endpoints."""

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        api_base_env: str = "OPENAI_BASE_URL",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: int = 120,
    ) -> None:
        super().__init__(max_new_tokens=max_new_tokens, temperature=temperature)
        self.model_id = model_id
        self.api_base = os.environ.get(api_base_env, "https://api.openai.com/v1").rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.timeout_s = timeout_s

    def describe(self) -> str:
        return f"openai_compatible:{self.model_id}:t={self.temperature}:n={self.max_new_tokens}"

    def _complete(self, prompt: str, max_new_tokens: int, temperature: float) -> GenerationResult:
        start = time.perf_counter()
        body = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_new_tokens,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.api_base + "/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(f"API backend HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"API backend request failed: {exc.reason}") from exc
        choice = (payload.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        usage = payload.get("usage") or {}
        return GenerationResult(
            text=text,
            llm_calls=1,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )


class CachingGenerator(Generator):
    """Persistent cache wrapper.

    A cache hit returns the original logical call counts, token counts, and
    latency. Caching speeds up development without changing reported metrics.
    """

    def __init__(self, inner: Generator, cache: Any) -> None:
        self.inner = inner
        self.cache = cache
        self.hits = 0

    def describe(self) -> str:
        return self.inner.describe()

    def _run(self, op: str, key_payload: dict[str, Any], fn: Any) -> GenerationResult:
        key = {"op": op, "inner": self.inner.describe(), **key_payload}
        cached = self.cache.get("generation", key)
        if cached is not None:
            self.hits += 1
            return GenerationResult(**cached)
        result = fn()
        self.cache.set("generation", key, result.to_dict())
        return result

    @staticmethod
    def _passages_key(passages: Sequence[Passage]) -> list[list[str]]:
        return [[p.id, p.text] for p in passages]

    def answer(self, question: str, passages: Sequence[Passage]) -> GenerationResult:
        # Include the full prompt so that prompt-template changes invalidate old
        # cache entries. The same prompt format is sent to instruction-tuned
        # backends and is harmless in keys for extractive backends.
        prompt = answer_prompt(question, passages)
        return self._run(
            "answer",
            {"question": question, "passages": self._passages_key(passages), "prompt": prompt},
            lambda: self.inner.answer(question, passages),
        )

    def rewrite_claim(self, question: str, claim: str, passages: Sequence[Passage]) -> GenerationResult:
        prompt = rewrite_prompt(question, claim, passages)
        return self._run(
            "rewrite",
            {
                "question": question,
                "claim": claim,
                "passages": self._passages_key(passages),
                "prompt": prompt,
            },
            lambda: self.inner.rewrite_claim(question, claim, passages),
        )

    def complete(self, prompt: str, max_new_tokens: int | None = None) -> GenerationResult:
        return self._run(
            "complete",
            {"prompt": prompt, "max_new_tokens": max_new_tokens},
            lambda: self.inner.complete(prompt, max_new_tokens=max_new_tokens),
        )


def make_generator(settings: Any) -> Generator:
    backend = settings.backend
    if backend == "extractive":
        return ExtractiveGenerator()
    if backend == "hf":
        return HFGenerator(
            model_id=settings.model_id,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            load_in_4bit=settings.load_in_4bit,
        )
    if backend == "llama_cpp":
        return LlamaCppGenerator(
            model_path=settings.model_id,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
        )
    if backend == "openai_compatible":
        return OpenAICompatibleGenerator(
            model_id=settings.model_id,
            max_new_tokens=settings.max_new_tokens,
            temperature=settings.temperature,
            api_base_env=settings.api_base_env,
            api_key_env=settings.api_key_env,
            timeout_s=settings.request_timeout_s,
        )
    raise ValueError(f"Unknown generation backend: {backend}")
