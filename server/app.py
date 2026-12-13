"""FastAPI SSE streaming server for the Custom PyTorch LLM Inference Engine."""

from __future__ import annotations

import asyncio
import copy
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from engine.naive import load_model_and_tokenizer
from engine.quantize import quantize_model_int8
from engine.streaming import stream_generate


SERVER_DIR = Path(__file__).resolve().parent
INDEX_HTML = SERVER_DIR / "index.html"
_STOP_SENTINEL = object()


def _env_flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class EngineState:
    """Holds models loaded once during FastAPI lifespan startup."""

    target_model_name: str = ""
    draft_model_name: str | None = None
    device: str = "cpu"
    tokenizer: PreTrainedTokenizerBase | None = None
    target_model: PreTrainedModel | None = None
    int8_model: PreTrainedModel | None = None
    draft_model: PreTrainedModel | None = None
    available_modes: list[str] = field(default_factory=list)
    inference_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


state = EngineState()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Input prompt text.")
    mode: Literal["naive", "kv_cache", "kv_cache_int8", "speculative"] = "kv_cache"
    max_new_tokens: int = Field(default=128, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    gamma: int = Field(default=4, ge=1, le=16)
    use_chat_template: bool = Field(
        default=True,
        description="Wrap prompt in the model's instruct chat template for direct Q&A.",
    )


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _next_or_stop(iterator: Any) -> Any:
    return next(iterator, _STOP_SENTINEL)


def _format_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    use_chat_template: bool,
) -> str:
    """Optionally apply the tokenizer's chat template (non-thinking mode for Qwen3)."""
    if not use_chat_template or not getattr(tokenizer, "chat_template", None):
        return prompt
    messages = [{"role": "user", "content": prompt}]
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Load configured models once on startup and release references on shutdown."""
    target_name = os.getenv("TARGET_MODEL", "Qwen/Qwen3-4B")
    draft_name = os.getenv("DRAFT_MODEL", "Qwen/Qwen3-0.6B")
    enable_draft = _env_flag("ENABLE_DRAFT", default=True)

    print(f"[server] Loading target model: {target_name} ...")
    target_model, tokenizer = load_model_and_tokenizer(target_name)
    device_str = str(target_model.device)

    # On CPU with large models (e.g. 4B in float32 = ~16 GB), skip the extra INT8
    # deepcopy by default to avoid system RAM OOM unless ENABLE_INT8=1 is set.
    default_int8 = (target_model.device.type == "cuda") or ("0.6B" in target_name)
    enable_int8 = _env_flag("ENABLE_INT8", default=default_int8)

    draft_model: PreTrainedModel | None = None
    resolved_draft_name: str | None = None
    if enable_draft:
        resolved_draft_name = draft_name
        if draft_name == target_name:
            print("[server] Draft model matches target — reusing target instance.")
            draft_model = target_model
        else:
            print(f"[server] Loading draft model: {draft_name} ...")
            draft_model, _ = load_model_and_tokenizer(draft_name, device=device_str)

    int8_model: PreTrainedModel | None = None
    if enable_int8:
        print("[server] Creating per-channel INT8 quantized model copy (W8A16) ...")
        int8_model = quantize_model_int8(copy.deepcopy(target_model))

    modes = ["naive", "kv_cache"]
    if int8_model is not None:
        modes.append("kv_cache_int8")
    if draft_model is not None:
        modes.append("speculative")

    state.target_model_name = target_name
    state.draft_model_name = resolved_draft_name
    state.device = device_str
    state.tokenizer = tokenizer
    state.target_model = target_model
    state.int8_model = int8_model
    state.draft_model = draft_model
    state.available_modes = modes
    state.inference_lock = asyncio.Lock()

    print(f"[server] Ready on {device_str} | modes={modes}")
    yield

    state.target_model = None
    state.int8_model = None
    state.draft_model = None
    state.tokenizer = None


app = FastAPI(
    title="Custom PyTorch LLM Inference Engine",
    description="SSE streaming API for naive, KV-cache, W8A16 INT8, and speculative decoding.",
    lifespan=lifespan,
)


@app.get("/")
async def serve_ui() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=404, detail="UI file server/index.html not found.")
    return FileResponse(INDEX_HTML)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok" if state.target_model is not None else "loading",
        "device": state.device,
        "target_model": state.target_model_name,
        "draft_model": state.draft_model_name,
        "int8_enabled": state.int8_model is not None,
        "available_modes": state.available_modes,
    }


@app.post("/generate/stream")
async def generate_stream(req: GenerateRequest, request: Request) -> StreamingResponse:
    if state.target_model is None or state.tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    if req.mode not in state.available_modes:
        raise HTTPException(
            status_code=400,
            detail=f"Mode '{req.mode}' is not enabled. Available modes: {state.available_modes}",
        )

    active_target = (
        state.int8_model if req.mode == "kv_cache_int8" else state.target_model
    )
    active_draft = state.draft_model if req.mode == "speculative" else None
    formatted_prompt = _format_prompt(state.tokenizer, req.prompt, req.use_chat_template)

    async def event_generator() -> AsyncIterator[str]:
        async with state.inference_lock:
            gen = stream_generate(
                mode=req.mode,
                target_model=active_target,  # type: ignore[arg-type]
                draft_model=active_draft,
                tokenizer=state.tokenizer,  # type: ignore[arg-type]
                prompt=formatted_prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_p=req.top_p,
                gamma=req.gamma,
            )
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    item = await asyncio.to_thread(_next_or_stop, gen)
                    if item is _STOP_SENTINEL:
                        break
                    event_type = item.get("event", "token")
                    yield _format_sse(event_type, item)
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                yield _format_sse("error", {"message": str(exc)})
            finally:
                try:
                    gen.close()
                except Exception:
                    pass

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
