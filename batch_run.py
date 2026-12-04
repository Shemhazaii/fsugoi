#!/usr/bin/env python3
# Single-process batch translator: load models once, single pass (no post-check
# retries), force horizontal rendering for Latin target text.
# Usage: .venv/bin/python batch_run.py IMG [IMG...] -o OUTDIR [-f webp]
#        [--font-color FFFF] or [--font-color FG:BG]  e.g. 000000:FFFFFF
import asyncio
import os
import sys
import time
from pathlib import Path

# must be set BEFORE importing engine/manga_translator
os.environ["ENGINE_POST_CHECK"] = "0"

import engine  # noqa: E402  (sets CUSTOM_OPENAI_* env, exposes get_translator/build_config)
from manga_translator.config import Alignment, Direction


async def main() -> int:
    args = sys.argv[1:]
    outdir = None
    fmt = "webp"
    font_color = None
    direction = "horizontal"
    no_hyphenation = False
    min_font = None
    font_offset = 0
    line_spacing = None
    alignment = "center"
    source_lang = None
    inputs: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "-o":
            outdir = args[i + 1]; i += 2
        elif a == "--src":
            source_lang = args[i + 1]; i += 2
        elif a == "-f":
            fmt = args[i + 1]; i += 2
        elif a == "--font-color":
            font_color = args[i + 1]; i += 2
        elif a == "--no-hyphenation":
            no_hyphenation = True; i += 1
        elif a == "--min-font":
            min_font = int(args[i + 1]); i += 2
        elif a == "--font-offset":
            font_offset = int(args[i + 1]); i += 2
        elif a == "--line-spacing":
            line_spacing = int(args[i + 1]); i += 2
        elif a == "--alignment":
            alignment = args[i + 1]; i += 2
        elif a == "--direction":
            direction = args[i + 1]; i += 2
        elif a == "--post-check":
            engine.POST_CHECK = True; i += 1
        else:
            inputs.append(a); i += 1
    if not inputs or not outdir:
        print(__doc__); return 2

    out = engine.ROOT / outdir
    out.mkdir(parents=True, exist_ok=True)

    t = engine.get_translator()  # warm once
    done = failed = 0
    t0 = time.time()
    for p in inputs:
        cfg = engine.build_config({"target_lang": "id", "translator": "custom_openai",
                                   "source_lang": source_lang})
        cfg.translator.gpt_config = engine.GPT_PROMPT_FILE
        cfg.translator.enable_post_translation_check = engine.POST_CHECK
        cfg.render.direction = Direction(direction)
        cfg.render.alignment = Alignment(alignment)
        if line_spacing is not None:
            cfg.render.line_spacing = line_spacing
        cfg.render.no_hyphenation = no_hyphenation
        cfg.render.font_size_offset = font_offset
        if min_font is not None:
            cfg.render.font_size_minimum = min_font
        if font_color:
            cfg.render.font_color = font_color
        dest = out / (Path(p).stem + f".{fmt}")
        ok = await t.translate_file(p, str(dest), {"overwrite": True}, cfg)
        if ok and dest.exists():
            done += 1
            print(f"OK   {dest}  ({time.time()-t0:.0f}s elapsed)", flush=True)
        else:
            failed += 1
            print(f"FAIL {p}", flush=True)
    print(f"DONE {done} ok / {failed} failed in {time.time()-t0:.0f}s")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
