#!/usr/bin/env python3
"""
Custom manga-translation engine speaking the Sugoi WebSocket protocol
(translation-service compatible), backed by upstream zyddnys/manga-image-translator
with Hy-MT3 via llama-server (custom_openai translator).

Protocol contract is pinned by translation-service's SugoiMessageHandler /
SugoiInitializationService / SugoiTranslationCoordinator:
  - translator_status   : {success, action, backend, active_backend, loaded_backends}
  - manga_module_status : {state in [unloaded,loading,ready,running,error], load_step,
                           loaded_components, active_jobs, translator_backend,
                           translator_ready, error, loaded_at, last_used_at}
    idle == state "ready" AND active_jobs empty (coordinator gate)
  - terminal events (manga_translation_result / _error / manga_folder_complete)
    MUST be followed by a fresh idle manga_module_status to release the service slot.
"""

import asyncio
import base64
import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

# ---------------------------------------------------------------- config ----
WS_PORT = int(os.environ.get("ENGINE_WS_PORT", "30767"))
LLAMA_BASE = os.environ.get("LLAMA_SERVER_BASE", "http://127.0.0.1:8180")
GPT_PROMPT_FILE = str(ROOT / "config" / "gpt.hymt3.yaml")
MODEL_DIR = str(ROOT / "models")
FILES_ROOT = ROOT / "files"
INPAINTER = os.environ.get("ENGINE_INPAINTER", "default")
OCR_MODEL = os.environ.get("ENGINE_OCR", "mocr")
DETECTOR = os.environ.get("ENGINE_DETECTOR", "default")
POST_CHECK = os.environ.get("ENGINE_POST_CHECK", "1") != "0"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s engine | %(message)s",
)
log = logging.getLogger("custom-engine")

# keys.py reads these env vars at import time -> set BEFORE importing manga_translator
def _llama_model_name() -> str:
    with urllib.request.urlopen(f"{LLAMA_BASE}/v1/models", timeout=10) as r:
        data = json.load(r)
    return data["data"][0]["id"]


os.environ["CUSTOM_OPENAI_API_BASE"] = f"{LLAMA_BASE}/v1"
os.environ["CUSTOM_OPENAI_API_KEY"] = "none"
try:
    _MODEL_NAME = _llama_model_name()
except Exception as e:  # llama-server not up yet; supervisor will retry via restart
    log.warning("could not fetch model name from llama-server: %s", e)
    _MODEL_NAME = os.environ.get(
        "ENGINE_MODEL_FALLBACK",
        "/home/shemhazai/Projects/sugoi/models/translation/"
        "Hy-MT3-7B-Q4_K_M.incompatible.gguf",
    )
os.environ["CUSTOM_OPENAI_MODEL"] = os.environ.get(
    "ENGINE_TRANSLATOR_MODEL", ""
) or _MODEL_NAME

from manga_translator.mode.local import MangaTranslatorLocal  # noqa: E402
from manga_translator.config import (  # noqa: E402
    Config,
    Detector,
    Inpainter,
    Ocr,
    Renderer,
    Translator,
)
from manga_translator.translators.common import VALID_LANGUAGES  # noqa: E402

SUPPORTED_TRANSLATORS = {
    # both service backends route to Hy-MT3 via llama-server in this engine
    # (upstream fork removed the google translator; Hy-MT3 output is stronger anyway)
    "offline": Translator.custom_openai,
    "google": Translator.custom_openai,
    "custom_openai": Translator.custom_openai,
}

# ---------------------------------------------------------------- state ----

class EngineState:
    def __init__(self):
        self.loaded_backends: list[str] = []
        self.active_backend: str | None = None
        self.source_lang = "auto"
        self.target_lang = "en"
        self.module_state = "unloaded"  # unloaded|loading|ready|running|error
        self.load_step: str | None = None
        self.loaded_components: list[str] = []
        self.active_jobs: list[dict] = []
        self.loaded_at: str | None = None
        self.last_used_at: str | None = None
        self.error = None


state = EngineState()
send_q: asyncio.Queue[str] = asyncio.Queue()
job_q: asyncio.Queue[dict] = asyncio.Queue()
WORKER: asyncio.Task | None = None
translator = None  # MangaTranslatorLocal, created lazily


def translator_status(action: str, backend: str | None = None) -> dict:
    return {
        "type": "translator_status",
        "success": True,
        "action": action,
        "backend": backend or state.active_backend,
        "active_backend": state.active_backend,
        "loaded_backends": list(state.loaded_backends),
        "source_lang": state.source_lang,
        "target_lang": state.target_lang,
    }


def module_status(error=None) -> dict:
    return {
        "type": "manga_module_status",
        "state": state.module_state,
        "load_step": state.load_step,
        "loaded_components": list(state.loaded_components),
        "active_jobs": list(state.active_jobs),
        "translator_backend": state.active_backend or "",
        "translator_ready": state.active_backend is not None,
        "error": error,
        "loaded_at": state.loaded_at,
        "last_used_at": state.last_used_at,
    }


def emit(payload: dict):
    send_q.put_nowait(json.dumps(payload))


def emit_status_busy(job_id: str, kind: str, path: str, stage: str = "queued"):
    state.module_state = "running"
    state.active_jobs = [
        {
            "job_id": job_id,
            "type": kind,
            "file_path": path,
            "stage": stage,
            "started_at": state.loaded_at,
        }
    ]
    emit(module_status())


def emit_status_idle():
    state.module_state = "ready"
    state.active_jobs = []
    state.last_used_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    emit(module_status())


# --------------------------------------------------------------- pipeline ----

def build_config(cmd: dict) -> Config:
    target = (cmd.get("target_lang") or "en").lower()
    from manga_translator.translators.common import ISO_639_1_TO_VALID_LANGUAGES
    target_lang = (
        ISO_639_1_TO_VALID_LANGUAGES.get(target)
        or VALID_LANGUAGES.get(target.upper())
    )
    if target_lang is None:
        raise ValueError(f"Unsupported target language: {target}")
    backend = cmd.get("translator") or "offline"
    if backend not in SUPPORTED_TRANSLATORS:
        raise ValueError(f"Unsupported translator backend: {backend}")

    cfg = Config()
    cfg.translator.translator = SUPPORTED_TRANSLATORS[backend]
    cfg.translator.target_lang = target_lang
    cfg.translator.skip_lang = None
    cfg.translator.no_text_lang_skip = False
    cfg.translator.enable_post_translation_check = POST_CHECK
    if backend == "offline":
        cfg.translator.gpt_config = GPT_PROMPT_FILE

    cfg.detector.detector = Detector(DETECTOR)
    cfg.detector.detection_size = 2048
    # OCR model choice: manga-ocr hallucinates kana on Western/Latin lettering,
    # so when the job declares a non-CJK source language, switch to the
    # Tesseract backend automatically.
    src = (cmd.get("source_lang") or "").lower()
    if src and src not in ("ja", "jp", "japanese", "zh", "chs", "cht", "ko", "kor", "auto", "all"):
        if os.environ.get("STRATA_API_KEY"):
            cfg.ocr.ocr = Ocr("strata")
            log.info("source_lang=%s -> OCR backend: strata vision (%s)", src, os.environ.get("STRATA_OCR_MODEL", "qwen3.8-flash-next-iq3_s"))
        else:
            cfg.ocr.ocr = Ocr("tesseract")
            log.info("source_lang=%s -> OCR backend: tesseract (no STRATA_API_KEY)", src)
    else:
        cfg.ocr.ocr = Ocr(OCR_MODEL)
    cfg.inpainter.inpainter = Inpainter(INPAINTER)
    # Mask-aware renderer: lays text inside the actual bubble mask (extracted
    # from the original image) instead of warping into the OCR bounding rect,
    # which let text spill out of jagged/irregular bubbles (with a font-size
    # fit search added in render_textblock_list_eng). Only used when target
    # language is horizontal (see LANGUAGE_ORIENTATION_PRESETS).
    cfg.render.renderer = Renderer.manga2Eng
    return cfg


def get_translator() -> MangaTranslatorLocal:
    global translator
    if translator is None:
        translator = MangaTranslatorLocal(
            {
                "verbose": os.environ.get("ENGINE_VERBOSE", "0") == "1",
                "attempts": 1,
                "ignore_errors": False,
                "model_dir": MODEL_DIR,
                "kernel_size": 3,
                "disable_memory_optimization": False,
            }
        )
        translator._progress_hooks.append(_progress_hook)
    return translator


CURRENT_JOB: dict | None = None


async def _progress_hook(stage, secondary):
    if CURRENT_JOB is None or secondary:
        return
    job = CURRENT_JOB
    job["seq"] += 1
    stage = str(stage).split(":", 1)[0][:40]
    if job["kind"] == "single":
        emit(
            {
                "type": "manga_translation_progress",
                "job_id": job["job_id"],
                "stage": stage,
                "current": job["seq"],
                "total": 0,
                "detail": stage,
            }
        )
    else:
        emit(
            {
                "type": "manga_folder_image_progress",
                "job_id": job["job_id"],
                "image_path": job["image_path"],
                "image_index": job["image_index"],
                "total_images": job["total_images"],
                "stage": stage,
                "current": job["seq"],
                "total": 0,
                "detail": stage,
            }
        )
    if state.active_jobs:
        state.active_jobs[0]["stage"] = stage


def image_dims(path: Path) -> tuple[int, int]:
    from PIL import Image

    with Image.open(path) as im:
        return im.width, im.height


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _adopt_output(dest: Path, ok: bool) -> None:
    """Ensure the pipeline output landed at dest; fork may save to result/final.png."""
    if dest.is_file():
        return
    result_dir = ROOT / "result"
    candidates = []
    if result_dir.is_dir():
        candidates = sorted(
            list(result_dir.glob("*/final.png"))
            + list(result_dir.glob("final.png")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
    if candidates:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(candidates[0].read_bytes())
        candidates[0].unlink()
    elif not ok:
        raise RuntimeError("pipeline reported failure / no output file")
    else:
        raise RuntimeError("pipeline finished but no output file was found")


async def run_single(cmd: dict):
    global CURRENT_JOB
    job_id = cmd["job_id"]
    src = (ROOT / cmd["file_path"]).resolve()
    if not src.is_file():
        emit(
            {
                "type": "manga_translation_error",
                "job_id": job_id,
                "stage": "preprocess",
                "error": f"file not found: {cmd['file_path']}",
            }
        )
        emit_status_idle()
        return

    emit_status_busy(job_id, "single", cmd["file_path"], "preprocess")
    CURRENT_JOB = {"job_id": job_id, "kind": "single", "seq": 0}
    try:
        t = get_translator()
        cfg = build_config(cmd)

        out_dir = FILES_ROOT / "results" / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / (src.stem + ".png")
        if dest.exists():
            dest.unlink()

        ok = await t.translate_file(
            str(src), str(dest), {"overwrite": True}, cfg
        )
        _adopt_output(dest, ok)
        w, h = image_dims(dest)
        emit(
            {
                "type": "manga_translation_result",
                "job_id": job_id,
                "file_path": cmd["file_path"],
                "translated_image_base64": encode_image(dest),
                "output_path": str(dest.relative_to(ROOT)),
                "width": w,
                "height": h,
            }
        )
        log.info("single job done: %s (%dx%d)", job_id, w, h)
    except Exception as e:
        log.exception("single job failed: %s", job_id)
        emit(
            {
                "type": "manga_translation_error",
                "job_id": job_id,
                "stage": state.active_jobs[0]["stage"] if state.active_jobs else "unknown",
                "error": f"{e.__class__.__name__}: {e}",
            }
        )
    finally:
        CURRENT_JOB = None
        emit_status_idle()


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


async def run_folder(cmd: dict):
    global CURRENT_JOB
    job_id = cmd["job_id"]
    folder = (ROOT / cmd["folder_path"]).resolve()
    out_dir = (ROOT / cmd["output_folder"]).resolve()
    if not folder.is_dir():
        emit(
            {
                "type": "manga_translation_error",
                "job_id": job_id,
                "stage": "preprocess",
                "error": f"folder not found: {cmd['folder_path']}",
            }
        )
        emit_status_idle()
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    images = sorted(
        p
        for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )
    emit(
        {
            "type": "manga_folder_images_found",
            "job_id": job_id,
            "total": len(images),
        }
    )

    t = None
    cfg = None
    try:
        t = get_translator()
        cfg = build_config(cmd)
    except Exception as e:
        emit(
            {
                "type": "manga_translation_error",
                "job_id": job_id,
                "stage": "preprocess",
                "error": f"{e.__class__.__name__}: {e}",
            }
        )
        emit_status_idle()
        return

    succeeded = failed = 0
    emit_status_busy(job_id, "folder", cmd["folder_path"], "preprocess")

    for idx, img in enumerate(images):
        rel = str(img.relative_to(ROOT))
        state.active_jobs[0] = {
            "job_id": job_id,
            "type": "folder",
            "file_path": cmd["folder_path"],
            "stage": f"image {idx + 1}/{len(images)}",
        }
        emit(
            {
                "type": "manga_folder_image_started",
                "job_id": job_id,
                "image_path": rel,
                "image_index": idx,
                "total_images": len(images),
            }
        )
        dest = out_dir / (img.stem + ".png")
        if dest.exists():
            dest.unlink()
        CURRENT_JOB = {
            "job_id": job_id,
            "kind": "folder",
            "seq": 0,
            "image_path": rel,
            "image_index": idx,
            "total_images": len(images),
        }
        try:
            ok = await t.translate_file(
                str(img), str(dest), {"overwrite": True}, cfg
            )
            _adopt_output(dest, ok)
            succeeded += 1
            emit(
                {
                    "type": "manga_folder_image_complete",
                    "job_id": job_id,
                    "image_path": rel,
                    "image_index": idx,
                    "total_images": len(images),
                    "output_path": str(dest.relative_to(ROOT)),
                }
            )
        except Exception:
            failed += 1
            log.exception("folder image failed: %s", img)
            emit(
                {
                    "type": "manga_folder_image_failed",
                    "job_id": job_id,
                    "image_path": rel,
                    "image_index": idx,
                    "total_images": len(images),
                }
            )
        finally:
            CURRENT_JOB = None

    emit(
        {
            "type": "manga_folder_complete",
            "job_id": job_id,
            "total": len(images),
            "succeeded": succeeded,
            "failed": failed,
            "output_folder": cmd["output_folder"],
        }
    )
    log.info(
        "folder job done: %s ok=%d fail=%d", job_id, succeeded, failed
    )
    emit_status_idle()


async def worker():
    while True:
        cmd = await job_q.get()
        try:
            if cmd["type"] == "translate_manga_image":
                await run_single(cmd)
            else:
                await run_folder(cmd)
        except Exception:
            log.exception("worker crashed on job %s", cmd.get("job_id"))


# --------------------------------------------------------------- commands ----

async def handle_command(ws, msg: dict):
    t = msg.get("type")
    if t == "get_translator_status":
        emit(translator_status("status"))
    elif t == "load_translator":
        backend = msg.get("backend") or "offline"
        if backend not in SUPPORTED_TRANSLATORS:
            emit(
                {
                    "type": "translator_status",
                    "success": False,
                    "action": "loaded",
                    "backend": backend,
                    "active_backend": state.active_backend,
                    "loaded_backends": list(state.loaded_backends),
                    "source_lang": state.source_lang,
                    "target_lang": state.target_lang,
                    "error": f"backend not available: {backend}",
                }
            )
            return
        if backend not in state.loaded_backends:
            state.loaded_backends.append(backend)
        emit(translator_status("loaded", backend))
    elif t == "set_translator":
        backend = msg.get("backend") or "offline"
        if backend not in state.loaded_backends:
            emit(
                {
                    "type": "translator_status",
                    "success": False,
                    "action": "activated",
                    "backend": backend,
                    "active_backend": state.active_backend,
                    "loaded_backends": list(state.loaded_backends),
                    "source_lang": state.source_lang,
                    "target_lang": state.target_lang,
                    "error": f"backend not loaded: {backend}",
                }
            )
            return
        state.active_backend = backend
        state.target_lang = msg.get("target_lang") or state.target_lang
        emit(translator_status("activated", backend))
    elif t == "get_manga_module_status":
        emit(module_status())
    elif t == "load_manga_module":
        state.source_lang = msg.get("source_lang") or "auto"
        state.target_lang = msg.get("target_lang") or "en"
        state.module_state = "loading"
        state.error = None
        for step in ("detector", "ocr", "inpainter", "translator"):
            state.load_step = step
            emit(module_status())
            await asyncio.sleep(0.05)
        state.module_state = "ready"
        state.loaded_components = ["detector", "ocr", "inpainter", "translator"]
        state.loaded_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        state.load_step = None
        emit(module_status())
        log.info(
            "manga module ready: %s -> %s via %s",
            state.source_lang,
            state.target_lang,
            state.active_backend,
        )
    elif t == "translate_manga_image":
        await job_q.put(msg)
    elif t == "translate_manga_folder":
        await job_q.put(msg)
    else:
        log.debug("ignoring command: %s", t)


# -------------------------------------------------------------- transport ----

async def sender(ws):
    while True:
        payload = await send_q.get()
        try:
            await ws.send(payload)
        except Exception:
            log.warning("dropping event, socket closed")


async def serve(ws):
    log.info("translation-service connected")
    snd = asyncio.create_task(sender(ws))
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                log.warning("non-json frame: %.120s", raw)
                continue
            await handle_command(ws, msg)
    finally:
        snd.cancel()
        log.info("translation-service disconnected")


async def main():
    import websockets

    FILES_ROOT.mkdir(exist_ok=True)
    log.info(
        "custom engine | ws=:%d llama=%s model=%s ocr=%s detector=%s inpainter=%s",
        WS_PORT,
        LLAMA_BASE,
        os.environ["CUSTOM_OPENAI_MODEL"],
        OCR_MODEL,
        DETECTOR,
        INPAINTER,
    )
    asyncio.create_task(worker())
    async with websockets.serve(
        serve, "0.0.0.0", WS_PORT, max_size=200 * 1024 * 1024
    ):
        await asyncio.Future()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
