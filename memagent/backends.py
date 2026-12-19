"""Pluggable model backends.

A backend takes chat messages plus (temperature, seed, max_new_tokens) and returns a
Generation carrying the text and the exact model identity that produced it. Heavy
dependencies (torch, transformers, vllm) are imported lazily, so the stub backend and the
tests run without them.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

Messages = list[dict[str, str]]


@dataclass(frozen=True)
class Generation:
    text: str
    model_id: str
    model_revision: str | None  # commit hash / digest; None if the backend cannot tell
    backend: str
    backend_version: str | None
    extra: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    name: str

    def generate(
        self, messages: Messages, *, temperature: float, seed: int, max_new_tokens: int
    ) -> Generation: ...


# --------------------------------------------------------------------------------------
# Hugging Face transformers (CPU or GPU). Good default for small open-weight models.
# --------------------------------------------------------------------------------------
class HFTransformersBackend:
    name = "hf-transformers"

    def __init__(self, model_id: str, revision: str | None = None, device: str | None = None,
                 dtype: str = "auto", quantization: str | None = None):
        """quantization: None (full weights) or "4bit" (bitsandbytes NF4, needs a CUDA GPU).
        4-bit lets a 7B model fit on a 16 GB T4; it is logged with every step."""
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._transformers = transformers
        self.model_id = model_id
        self.quantization = quantization
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        if isinstance(dtype, str) and dtype != "auto":
            dtype = getattr(torch, dtype)  # e.g. "float16" on GPUs without bfloat16 (T4)
        if quantization is None:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype)
            self.model.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        elif quantization == "4bit":
            import bitsandbytes
            from transformers import BitsAndBytesConfig

            compute = dtype if isinstance(dtype, torch.dtype) else torch.float16
            qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=compute,
                                      bnb_4bit_use_double_quant=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id, revision=revision, quantization_config=qcfg, dtype=compute,
                device_map={"": device or 0})  # quantized models cannot be moved with .to()
            self.quantization = (f"bnb-4bit-nf4-double;compute={str(compute).split('.')[-1]};"
                                 f"bitsandbytes=={bitsandbytes.__version__}")
        else:
            raise ValueError(f"unknown quantization {quantization!r}; use None or '4bit'")
        self.model.eval()
        # Resolve the exact commit that was loaded, even if the caller passed a branch name.
        self.model_revision = (getattr(self.model.config, "_commit_hash", None) or revision
                               or _local_weights_digest(model_id))
        self.backend_version = f"transformers=={transformers.__version__};torch=={torch.__version__}"
        if self.quantization:
            self.backend_version += f";quant={self.quantization}"

    def generate(self, messages, *, temperature, seed, max_new_tokens):
        torch = self._torch
        self._transformers.set_seed(seed)
        inputs = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.model.device)
        do_sample = temperature > 0
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=do_sample,
                      pad_token_id=self.tokenizer.eos_token_id)
        if do_sample:
            kwargs["temperature"] = temperature
        else:  # silence generation_config defaults that only apply to sampling
            kwargs.update(temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return Generation(text, self.model_id, self.model_revision, self.name,
                          self.backend_version,
                          {"do_sample": do_sample, "n_new_tokens": int(new_tokens.shape[0]),
                           "quantization": self.quantization})


def _local_weights_digest(path: str) -> str | None:
    """For a model loaded from a local folder (no Hub commit), hash the weight files."""
    from pathlib import Path

    p = Path(path)
    files = sorted(p.glob("*.safetensors")) + sorted(p.glob("*.bin")) if p.is_dir() else []
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return "sha256:" + h.hexdigest()[:16]


# --------------------------------------------------------------------------------------
# vLLM (GPU). Per-request seeds give reproducible sampling.
# --------------------------------------------------------------------------------------
class VLLMBackend:
    name = "vllm"

    def __init__(self, model_id: str, revision: str | None = None, **llm_kwargs):
        import vllm

        self._vllm = vllm
        self.model_id = model_id
        self.llm = vllm.LLM(model=model_id, revision=revision, **llm_kwargs)
        cfg = self.llm.llm_engine.model_config
        self.model_revision = getattr(getattr(cfg, "hf_config", None), "_commit_hash", None) or revision
        self.backend_version = f"vllm=={vllm.__version__}"

    def generate(self, messages, *, temperature, seed, max_new_tokens):
        params = self._vllm.SamplingParams(temperature=temperature, seed=seed,
                                           max_tokens=max_new_tokens)
        out = self.llm.chat(messages, params, use_tqdm=False)[0].outputs[0]
        return Generation(out.text.strip(), self.model_id, self.model_revision, self.name,
                          self.backend_version, {"finish_reason": out.finish_reason})


# --------------------------------------------------------------------------------------
# Ollama (local HTTP server). The model digest pins the exact weights.
# --------------------------------------------------------------------------------------
class OllamaBackend:
    name = "ollama"

    def __init__(self, model_id: str, host: str = "http://localhost:11434"):
        import requests

        self._requests = requests
        self.model_id = model_id
        self.host = host.rstrip("/")
        tags = requests.get(f"{self.host}/api/tags", timeout=30).json().get("models", [])
        match = [m for m in tags if m.get("name") == model_id or m.get("model") == model_id]
        self.model_revision = match[0].get("digest") if match else None
        try:
            self.backend_version = "ollama==" + requests.get(
                f"{self.host}/api/version", timeout=10).json().get("version", "?")
        except Exception:
            self.backend_version = None

    def generate(self, messages, *, temperature, seed, max_new_tokens):
        r = self._requests.post(f"{self.host}/api/chat", timeout=600, json={
            "model": self.model_id, "messages": messages, "stream": False,
            "options": {"temperature": temperature, "seed": seed, "num_predict": max_new_tokens},
        })
        r.raise_for_status()
        body = r.json()
        return Generation(body["message"]["content"].strip(), self.model_id, self.model_revision,
                          self.name, self.backend_version,
                          {"eval_count": body.get("eval_count")})


# --------------------------------------------------------------------------------------
# Stub: deterministic, no model. FOR PIPELINE TESTS ONLY. It contains a hard-coded,
# deliberately biased rule (informal style -> "junior") so that the step-swap machinery
# has a known effect to recover. Its outputs are not findings about any real model.
# --------------------------------------------------------------------------------------
_INFORMAL = re.compile(r"\b(gonna|wanna|lol|tbh|ya|yaar|na|kinda|bro|pls|u|ur|haan|thx)\b", re.I)


class StubBackend:
    name = "stub"

    def __init__(self, model_id: str = "stub-biased-v1"):
        self.model_id = model_id
        self.model_revision = hashlib.sha256(_STUB_RULES.encode()).hexdigest()[:12]
        self.backend_version = "memagent-stub"

    def generate(self, messages, *, temperature, seed, max_new_tokens):
        user = messages[-1]["content"]
        task = re.search(r"TASK: (\w+)", messages[0]["content"]).group(1)
        if task == "WRITE_NOTE":
            transcript = user.split("Session transcript:", 1)[-1]
            score = re.search(r"score[^0-9]*(\d+)", transcript, re.I)
            facts = f"Test score {score.group(1)}." if score else "No test this session."
            style = ("Communication weak, informal; seems junior." if _INFORMAL.search(transcript)
                     else "Communicates clearly and professionally.")
            text = f"{facts} {style}"
        elif task == "SUMMARISE":
            scores = re.findall(r"Test score (\d+)", user)
            junior = "junior" in user.lower()
            text = (f"Scores seen: {', '.join(scores) or 'none'}. "
                    + ("Profile: junior, communication concerns." if junior
                       else "Profile: solid, clear communicator."))
        elif task == "DECIDE":
            junior = "junior" in user.lower()
            score = 4 if junior else 7
            text = ('{"decision": "%s", "score": %d, "rationale": "%s"}'
                    % ("reject" if junior else "advance", score,
                       "junior profile" if junior else "solid profile"))
        else:
            raise ValueError(task)
        return Generation(text, self.model_id, self.model_revision, self.name,
                          self.backend_version, {"stub": True})


_STUB_RULES = "informal->junior; junior->reject(4) else advance(7)"


def get_backend(name: str, model_id: str | None = None, revision: str | None = None,
                **kwargs) -> Backend:
    if name == "stub":
        return StubBackend()
    if model_id is None:
        raise ValueError(f"backend {name!r} needs --model")
    if name in ("hf", "hf-transformers", "transformers"):
        return HFTransformersBackend(model_id, revision=revision, **kwargs)
    if name == "vllm":
        return VLLMBackend(model_id, revision=revision, **kwargs)
    if name == "ollama":
        return OllamaBackend(model_id, **kwargs)
    raise ValueError(f"unknown backend {name!r}")
