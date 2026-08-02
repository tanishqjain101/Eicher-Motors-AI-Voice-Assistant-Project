"""FastAPI entrypoint for the Eicher Voice Copilot POC."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter, time
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from audio_utils import (
    is_playable_audio_file,
    normalize_audio,
    save_fallback_tts,
    save_generated_audio,
)
from cache import get_cached_answer
from demo_mode import get_demo_response
from ingest import ingest_manuals
from model_loader import get_model_and_processor, get_model_status, is_model_loaded
from prompts import (
    MANUAL_NOT_FOUND_RESPONSE,
    NON_EICHER_RESPONSE,
    SYSTEM_PROMPT_HINDI_FIRST,
    UNCLEAR_RESPONSE,
    QueryCategory,
    QueryIntent,
    build_manual_answer_prompt,
    normalize_query,
    process_query,
)
from rag import is_rag_ready, retrieve_sources


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "data" / "outputs"
DEMO_MODE = os.getenv("EICHER_DEMO_MODE", "false").lower() in {"1", "true", "yes"}


app = FastAPI(title="Eicher Voice Copilot", version="0.1.0")
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "null",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 5


class TextQueryRequest(BaseModel):
    query: str | None = None
    text: str | None = None


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Basic service health check."""
    try:
        model_status = get_model_status()
    except Exception as exc:
        model_status = {
            "model_loaded": False,
            "processor_loaded": False,
            "model_name": "Qwen/Qwen2.5-Omni-7B",
            "model_error": str(exc),
        }

    model_loaded = model_status.get("model_loaded", False)
    demo_mode = DEMO_MODE or not model_loaded
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_name": model_status.get("model_name"),
        "model_error": model_status.get("model_error"),
        "rag_ready": is_rag_ready(),
        "demo_mode": demo_mode,
    }


def _torch_runtime_status() -> dict[str, Any]:
    try:
        import torch
    except Exception:
        return {
            "cuda_available": False,
            "device_name": None,
            "memory_allocated_gb": 0,
        }

    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else None
    memory_allocated_gb = (
        round(torch.cuda.memory_allocated(0) / (1024**3), 3)
        if cuda_available
        else 0
    )
    return {
        "cuda_available": cuda_available,
        "device_name": device_name,
        "memory_allocated_gb": memory_allocated_gb,
    }


def _qwen_import_status() -> dict[str, Any]:
    try:
        import qwen_omni_utils  # noqa: F401
        from transformers import (  # noqa: F401
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniProcessor,
        )

        return {
            "qwen_imports_ok": True,
            "qwen_import_error": None,
        }
    except Exception as exc:
        return {
            "qwen_imports_ok": False,
            "qwen_import_error": str(exc),
        }


@app.get("/model-test")
def model_test(load: bool = False) -> dict[str, Any]:
    """Verify Qwen runtime readiness; use load=true for full 7B loading."""
    runtime_status = _torch_runtime_status()
    import_status = _qwen_import_status()

    if not load:
        model_status = get_model_status()
        return {
            "load_attempted": False,
            "model_loaded": model_status.get("model_loaded", False),
            "processor_loaded": model_status.get("processor_loaded", False),
            "model_name": model_status.get("model_name"),
            "model_error": model_status.get("model_error"),
            "message": "Runtime imports checked. Call /model-test?load=true to load Qwen2.5-Omni-7B.",
            **runtime_status,
            **import_status,
        }

    try:
        _, processor = get_model_and_processor()
        model_status = get_model_status()
        return {
            "load_attempted": True,
            "model_loaded": is_model_loaded(),
            "processor_loaded": processor is not None,
            "model_name": model_status["model_name"],
            "model_error": model_status["model_error"],
            **runtime_status,
            **import_status,
        }
    except Exception as exc:
        model_status = get_model_status()
        runtime_status = _torch_runtime_status()
        return {
            "load_attempted": True,
            "model_loaded": False,
            "processor_loaded": False,
            "model_name": model_status.get("model_name", "Qwen/Qwen2.5-Omni-7B"),
            "model_error": model_status.get("model_error") or str(exc),
            **runtime_status,
        }


@app.get("/qwen-smoke-test")
def qwen_smoke_test(
    prompt: str = "Namaste, Eicher driver ko Hindi mein short reply do.",
    load: bool = False,
) -> dict[str, Any]:
    """Run a minimal text-only Qwen generation smoke test."""
    runtime_status = _torch_runtime_status()
    started_at = perf_counter()

    if not is_model_loaded() and not load:
        return {
            "success": False,
            "model_loaded": False,
            "model_name": get_model_status().get("model_name"),
            "model_error": "Model is not loaded. Call /model-test?load=true or /qwen-smoke-test?load=true.",
            "elapsed_ms": _elapsed_ms(started_at),
            **runtime_status,
            **_qwen_import_status(),
        }

    try:
        answer_text = _generate_answer_text(
            "Reply in one short Hindi/Hinglish sentence.\n\n"
            f"User test prompt: {prompt}"
        )
        return {
            "success": True,
            "model_loaded": is_model_loaded(),
            "model_name": get_model_status().get("model_name"),
            "prompt": prompt,
            "response_text": answer_text,
            "elapsed_ms": _elapsed_ms(started_at),
            **runtime_status,
            **_qwen_import_status(),
        }
    except Exception as exc:
        return {
            "success": False,
            "model_loaded": is_model_loaded(),
            "model_name": get_model_status().get("model_name"),
            "model_error": str(exc),
            "elapsed_ms": _elapsed_ms(started_at),
            **runtime_status,
            **_qwen_import_status(),
        }


@app.post("/ingest")
def ingest() -> dict[str, Any]:
    """Run local manual ingestion into the FAISS vector store."""
    try:
        return ingest_manuals()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/retrieve")
def retrieve_get(query: str, top_k: int = 5) -> dict[str, Any]:
    """Retrieve relevant Eicher manual chunks for quick integration checks."""
    try:
        normalized = normalize_query(query)
        sources = retrieve_sources(normalized, top_k=top_k)
        return {
            "query": query,
            "normalized_query": normalized,
            "retrieved_sources": sources,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/retrieve")
def retrieve_post(request: RetrieveRequest) -> dict[str, Any]:
    """Retrieve relevant Eicher manual chunks."""
    return retrieve_get(request.query, request.top_k)


async def _save_uploaded_audio(audio_file: UploadFile, timestamp: int) -> Path:
    suffix = Path(audio_file.filename or "upload.webm").suffix or ".webm"
    input_wav_path = OUTPUTS_DIR / f"input_{timestamp}.wav"

    with NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_path = Path(temp_file.name)
        temp_file.write(await audio_file.read())

    try:
        normalize_audio(str(temp_path), str(input_wav_path))
    finally:
        temp_path.unlink(missing_ok=True)

    return input_wav_path


def _model_device(model: Any) -> Any:
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _prepare_inputs(processor: Any, model: Any, conversation: list[dict[str, Any]]) -> Any:
    from qwen_omni_utils import process_mm_info

    use_audio_in_video = False
    text = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        tokenize=False,
    )
    audios, images, videos = process_mm_info(
        conversation,
        use_audio_in_video=use_audio_in_video,
    )
    inputs = processor(
        text=text,
        audio=audios,
        images=images,
        videos=videos,
        return_tensors="pt",
        padding=True,
        use_audio_in_video=use_audio_in_video,
    )

    # Official Qwen2.5-Omni examples move the full BatchFeature to device/dtype.
    # Keep this local so it can be adjusted if a Transformers version changes.
    return inputs.to(_model_device(model)).to(model.dtype)


def _decode_text(processor: Any, generated: Any) -> str:
    text_ids = generated[0] if isinstance(generated, tuple) else generated
    decoded = processor.batch_decode(
        text_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return decoded[0].strip() if decoded else ""


def _generate_text_from_audio(audio_path: Path) -> str:
    model, processor = get_model_and_processor()
    conversation = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "You are an Eicher vehicle voice assistant. "
                        "Transcribe the driver's spoken query only."
                    ),
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "audio", "audio": str(audio_path)}],
        },
    ]
    inputs = _prepare_inputs(processor, model, conversation)
    generated = model.generate(**inputs, return_audio=False)
    return _decode_text(processor, generated)


def _generate_answer_text(prompt: str) -> str:
    model, processor = get_model_and_processor()
    conversation = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT_HINDI_FIRST}],
        },
        {"role": "user", "content": [{"type": "text", "text": prompt}]},
    ]
    inputs = _prepare_inputs(processor, model, conversation)
    generated = model.generate(**inputs, return_audio=False)
    return _decode_text(processor, generated)


def _fallback_manual_answer(sources: list[dict[str, Any]]) -> str:
    """Safe grounded fallback if Qwen text generation cannot run locally."""
    if not sources:
        return MANUAL_NOT_FOUND_RESPONSE

    first_source = sources[0]
    filename = first_source.get("filename") or "available manual"
    return (
        "Meaning:\n"
        f"Available Eicher manual context mein {filename} se related information mili hai.\n"
        "Action:\n"
        "Retrieved manual source ko verify karke dashboard warning/service instruction follow karein.\n"
        "Safety:\n"
        "Agar warning safety-critical ho, vehicle ko safe jagah par rok kar inspect karein.\n"
        "Support:\n"
        "Exact specification ya repair step ke liye Eicher service support se contact karein."
    )


def _generate_answer_audio(answer_text: str, timestamp: int) -> str | None:
    model, processor = get_model_and_processor()
    conversation = [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "Speak the given Hindi/Hinglish answer clearly for a driver.",
                }
            ],
        },
        {"role": "user", "content": [{"type": "text", "text": answer_text}]},
    ]
    inputs = _prepare_inputs(processor, model, conversation)

    # Qwen2.5-Omni official usage returns `(text_ids, audio)` for audio output.
    # Some Transformers builds may expose slightly different knobs; keep the
    # call explicit and return no audio if this optional step fails.
    generated = model.generate(**inputs, return_audio=True, spk="Chelsie")
    if not isinstance(generated, tuple) or len(generated) < 2:
        return None

    answer_audio_path = OUTPUTS_DIR / f"answer_{timestamp}.wav"
    save_generated_audio(generated[1], str(answer_audio_path))
    if not is_playable_audio_file(str(answer_audio_path)):
        answer_audio_path.unlink(missing_ok=True)
        return None
    return f"/outputs/{answer_audio_path.name}"


def generate_fallback_audio(answer_text: str, timestamp: int) -> str:
    """Generate a validated browser-playable fallback answer audio file."""
    answer_audio_base_path = OUTPUTS_DIR / f"answer_{timestamp}"
    generated_path = Path(save_fallback_tts(answer_text, str(answer_audio_base_path)))

    if not is_playable_audio_file(str(generated_path)):
        raise RuntimeError(f"Fallback TTS generated an invalid file: {generated_path}")

    return f"/outputs/{generated_path.name}"


def _generate_required_answer_audio(answer_text: str, timestamp: int) -> str:
    """Generate answer audio with Qwen first, then validated fallback TTS."""
    if not _should_use_demo_mode():
        try:
            qwen_audio_path = _generate_answer_audio(answer_text, timestamp)
            if qwen_audio_path:
                return qwen_audio_path
        except Exception:
            pass

    return generate_fallback_audio(answer_text, timestamp)


def _absolute_audio_url(request: Request, audio_path: str | None) -> str | None:
    """Convert a generated /outputs path into a browser-playable absolute URL."""
    if not audio_path:
        return None

    if audio_path.startswith("http://") or audio_path.startswith("https://"):
        return audio_path

    return str(request.url_for("outputs", path=audio_path.replace("/outputs/", "")))


def _should_use_demo_mode() -> bool:
    """Keep demos stable when the production Qwen path is unavailable."""
    return DEMO_MODE


def _elapsed_ms(start: float) -> int:
    return round((perf_counter() - start) * 1000)


def _new_latency() -> dict[str, Any]:
    return {
        "total_ms": 0,
        "intent_ms": 0,
        "generation_ms": 0,
        "tts_ms": 0,
    }


def _finalize_latency(latency: dict[str, int], total_start: float) -> dict[str, int]:
    latency["total_ms"] = _elapsed_ms(total_start)
    print(f"/voice-query latency: {latency}")
    return {
        "total_ms": latency.get("total_ms", 0),
        "intent_ms": latency.get("intent_ms", 0),
        "generation_ms": latency.get("generation_ms", 0),
        "tts_ms": latency.get("tts_ms", 0),
    }


def _response_payload(
    request: Request,
    *,
    detected_query_text: str,
    normalized_query: str,
    answer_text: str,
    retrieved_sources: list[dict[str, Any]],
    timestamp: int,
    latency: dict[str, Any],
    total_start: float,
    demo_mode: bool,
    model_used: str,
    intent: str | None = None,
    category: str | None = None,
    matched_keyword: str | None = None,
) -> dict[str, Any]:
    if not intent or not category:
        classification = process_query(detected_query_text)
        intent = classification.intent.value
        category = classification.category.value
        matched_keyword = classification.matched_keyword

    stage_start = perf_counter()
    try:
        answer_audio_file_path = _generate_required_answer_audio(answer_text, timestamp)
        answer_audio_url = _absolute_audio_url(request, answer_audio_file_path)
    except Exception as exc:
        latency["tts_ms"] = _elapsed_ms(stage_start)
        raise HTTPException(
            status_code=500,
            detail=f"Answer text generated but TTS audio generation failed: {exc}",
        ) from exc

    latency["tts_ms"] = _elapsed_ms(stage_start)
    if not answer_audio_url:
        raise HTTPException(
            status_code=500,
            detail="Answer text generated but answer_audio_url could not be built.",
        )

    return {
        "success": True,
        "detected_query_text": detected_query_text,
        "normalized_query": normalized_query,
        "category": category,
        "intent": intent,
        "answer_text": answer_text or UNCLEAR_RESPONSE,
        "answer_audio_url": answer_audio_url,
        "model_used": model_used,
        "demo_mode": demo_mode,
        "retrieved_sources": retrieved_sources,
        "latency": _finalize_latency(latency, total_start),
        "error": None,
    }


@app.post("/voice-query")
async def voice_query(
    request: Request,
    audio_file: UploadFile = File(...),
    detected_text: str | None = Form(default=None),
    debug_query_text: str | None = Form(default=None),
) -> dict[str, Any]:
    """Process a driver voice query through Qwen, guardrails, and local RAG."""
    total_start = perf_counter()
    latency = _new_latency()
    timestamp = int(time() * 1000)
    demo_mode = _should_use_demo_mode() or not is_model_loaded()

    stage_start = perf_counter()
    try:
        input_audio_path = await _save_uploaded_audio(audio_file, timestamp)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Audio save failed: {exc}",
        ) from exc
    latency["audio_save_ms"] = _elapsed_ms(stage_start)

    print("Incoming detected_text:", detected_text)
    print("Incoming query:", debug_query_text)

    stage_start = perf_counter()
    try:
        if detected_text and detected_text.strip():
            detected_query_text = detected_text.strip()
            demo_mode = True
        elif debug_query_text and debug_query_text.strip():
            detected_query_text = debug_query_text.strip()
            demo_mode = True
        elif not demo_mode:
            detected_query_text = _generate_text_from_audio(input_audio_path)
        else:
            detected_query_text = ""
    except Exception as exc:
        print("Qwen audio understanding failed:", exc)
        detected_query_text = ""
        demo_mode = True
    finally:
        latency["audio_understanding_ms"] = _elapsed_ms(stage_start)

    detected_query_text = detected_query_text.strip()
    print("Final query used:", detected_query_text)

    try:
        stage_start = perf_counter()
        classification = process_query(detected_query_text)
        normalized_query = classification.normalized_query
        query_category = classification.category
        latency["intent_ms"] = _elapsed_ms(stage_start)
        print("Matched intent:", classification.intent.value)
        print("Matched category:", classification.category.value)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Guardrail processing failed: {exc}",
        ) from exc

    if not detected_query_text:
        return _response_payload(
            request,
            detected_query_text="",
            normalized_query="",
            answer_text=UNCLEAR_RESPONSE,
            retrieved_sources=[],
            intent=QueryIntent.UNCLEAR.value,
            category=QueryCategory.UNCLEAR.value,
            matched_keyword=None,
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=True,
            model_used="demo",
        )

    if demo_mode:
        demo_response = get_demo_response(detected_query_text)
        return _response_payload(
            request,
            detected_query_text=demo_response["detected_query_text"],
            normalized_query=demo_response["normalized_query"],
            answer_text=demo_response["answer_text"],
            retrieved_sources=demo_response["retrieved_sources"],
            intent=demo_response["intent"],
            category=demo_response["category"],
            matched_keyword=demo_response["matched_keyword"],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=True,
            model_used="demo",
        )

    if query_category == QueryCategory.NON_EICHER:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=NON_EICHER_RESPONSE,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    if query_category == QueryCategory.UNCLEAR:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=UNCLEAR_RESPONSE,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    cached_answer = get_cached_answer(normalized_query)
    if cached_answer:
        answer_text = cached_answer["answer_text"]
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=answer_text,
            retrieved_sources=[
                {
                    "source": cached_answer["source"],
                    "matched_question": cached_answer["matched_question"],
                }
            ],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    stage_start = perf_counter()
    retrieved_sources = retrieve_sources(normalized_query, top_k=5)
    latency["retrieval_ms"] = _elapsed_ms(stage_start)

    if not retrieved_sources:
        answer_text = MANUAL_NOT_FOUND_RESPONSE
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=answer_text,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    final_prompt = build_manual_answer_prompt(normalized_query, retrieved_sources)

    try:
        stage_start = perf_counter()
        answer_text = _generate_answer_text(final_prompt) or _fallback_manual_answer(
            retrieved_sources
        )
    except Exception:
        answer_text = _fallback_manual_answer(retrieved_sources)
    finally:
        latency["generation_ms"] = _elapsed_ms(stage_start)

    return _response_payload(
        request,
        detected_query_text=detected_query_text,
        normalized_query=normalized_query,
        answer_text=answer_text,
        retrieved_sources=retrieved_sources,
        timestamp=timestamp,
        latency=latency,
        total_start=total_start,
        demo_mode=False,
        model_used="qwen2.5-omni",
    )


@app.post("/text-query")
def text_query(request: Request, payload: TextQueryRequest) -> dict[str, Any]:
    """Process a typed driver query through the same guardrails and answer path."""
    total_start = perf_counter()
    latency = _new_latency()
    timestamp = int(time() * 1000)
    demo_mode = _should_use_demo_mode() or not is_model_loaded()
    detected_query_text = (payload.query or payload.text or "").strip()

    print("Incoming detected_text:", None)
    print("Incoming query:", detected_query_text)
    print("Final query used:", detected_query_text)

    try:
        stage_start = perf_counter()
        classification = process_query(detected_query_text)
        normalized_query = classification.normalized_query
        query_category = classification.category
        latency["intent_ms"] = _elapsed_ms(stage_start)
        print("Matched intent:", classification.intent.value)
        print("Matched category:", classification.category.value)
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Guardrail processing failed: {exc}",
        ) from exc

    if not detected_query_text:
        return _response_payload(
            request,
            detected_query_text="",
            normalized_query="",
            answer_text=UNCLEAR_RESPONSE,
            retrieved_sources=[],
            intent=QueryIntent.UNCLEAR.value,
            category=QueryCategory.UNCLEAR.value,
            matched_keyword=None,
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=True,
            model_used="demo",
        )

    if demo_mode:
        demo_response = get_demo_response(detected_query_text)
        return _response_payload(
            request,
            detected_query_text=demo_response["detected_query_text"],
            normalized_query=demo_response["normalized_query"],
            answer_text=demo_response["answer_text"],
            retrieved_sources=demo_response["retrieved_sources"],
            intent=demo_response["intent"],
            category=demo_response["category"],
            matched_keyword=demo_response["matched_keyword"],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=True,
            model_used="demo",
        )

    if query_category == QueryCategory.NON_EICHER:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=NON_EICHER_RESPONSE,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    if query_category == QueryCategory.UNCLEAR:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=UNCLEAR_RESPONSE,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    cached_answer = get_cached_answer(normalized_query)
    if cached_answer:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=cached_answer["answer_text"],
            retrieved_sources=[
                {
                    "source": cached_answer["source"],
                    "matched_question": cached_answer["matched_question"],
                }
            ],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    stage_start = perf_counter()
    retrieved_sources = retrieve_sources(normalized_query, top_k=5)
    latency["retrieval_ms"] = _elapsed_ms(stage_start)

    if not retrieved_sources:
        return _response_payload(
            request,
            detected_query_text=detected_query_text,
            normalized_query=normalized_query,
            answer_text=MANUAL_NOT_FOUND_RESPONSE,
            retrieved_sources=[],
            timestamp=timestamp,
            latency=latency,
            total_start=total_start,
            demo_mode=False,
            model_used="fallback-rules",
        )

    final_prompt = build_manual_answer_prompt(normalized_query, retrieved_sources)
    try:
        stage_start = perf_counter()
        answer_text = _generate_answer_text(final_prompt) or _fallback_manual_answer(
            retrieved_sources
        )
    except Exception:
        answer_text = _fallback_manual_answer(retrieved_sources)
    finally:
        latency["generation_ms"] = _elapsed_ms(stage_start)

    return _response_payload(
        request,
        detected_query_text=detected_query_text,
        normalized_query=normalized_query,
        answer_text=answer_text,
        retrieved_sources=retrieved_sources,
        timestamp=timestamp,
        latency=latency,
        total_start=total_start,
        demo_mode=False,
        model_used="qwen2.5-omni",
    )
