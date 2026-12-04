import asyncio
import base64
import io
import json
import os
import urllib.request
from typing import List

import cv2
import numpy as np

from .common import OfflineOCR
from ..config import OcrConfig
from ..utils import Quadrilateral


class ModelStrataOCR(OfflineOCR):
    """Vision-LLM OCR backend via the strata gateway (OpenAI-compatible).

    Sends each detected textline crop to a vision model (default
    qwen3.8-flash-next-iq3_s) and takes its verbatim transcription.
    Reads stylized Western block lettering that Tesseract garbles
    (KANDOR, SUNSTONE...). Configured through env:
      STRATA_API_BASE  (default http://localhost:30081/v1)
      STRATA_API_KEY   (required)
      STRATA_OCR_MODEL (default qwen3.8-flash-next-iq3_s)
    """
    _MODEL_SUB_DIR = 'ocr'
    PROMPT = ('Transcribe the text in this image verbatim, exactly as printed '
              '(keep capitalization and punctuation, one line per text line). '
              'If there is no text, output EMPTY. Output nothing else.')

    async def _load(self, device: str):
        self.base = os.environ.get('STRATA_API_BASE', 'http://localhost:30081/v1').rstrip('/')
        self.key = os.environ.get('STRATA_API_KEY', '')
        self.model = os.environ.get('STRATA_OCR_MODEL', 'qwen3.8-flash-next-iq3_s')
        if not self.key:
            raise RuntimeError('STRATA_API_KEY env not set')

    async def _unload(self):
        pass

    def _crop(self, strip: np.ndarray) -> str:
        # VLMs read better with bigger crops; pad + upscale short lines
        h = strip.shape[0]
        if h < 64:
            s = 64.0 / max(8, h)
            strip = cv2.resize(strip, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        pad = cv2.copyMakeBorder(strip, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        ok, enc = cv2.imencode('.jpg', pad, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return base64.b64encode(enc).decode()

    def _post(self, b64: str) -> str:
        req = urllib.request.Request(
            self.base + '/chat/completions',
            headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key},
            data=json.dumps({
                'model': self.model, 'temperature': 0.0, 'max_tokens': 200,
                'messages': [{'role': 'user', 'content': [
                    {'type': 'text', 'text': self.PROMPT},
                    {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + b64}},
                ]}],
            }).encode())
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)['choices'][0]['message']['content'].strip()

    def _colors(self, strip: np.ndarray):
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dark = strip[g < thr]
        light = strip[g >= thr]
        fg = dark.mean(axis=0) if len(dark) else np.zeros(3)
        bg = light.mean(axis=0) if len(light) else np.zeros(3)
        if fg.mean() > bg.mean():
            fg, bg = bg, fg
        return [int(c) for c in fg], [int(c) for c in bg]

    async def _infer(self, image: np.ndarray, textlines: List[Quadrilateral],
                     config: OcrConfig, verbose: bool = False, ignore_bubble: int = 0) -> List[Quadrilateral]:
        quads = list(self._generate_text_direction(textlines))
        sem = asyncio.Semaphore(6)

        async def one(q, d):
            strip = q.get_transformed_region(image, 'h' if d != 'v' else 'v', 64)
            if strip.shape[0] < 4 or strip.shape[1] < 8:
                strip = q.get_transformed_region(image, 'h', 64)
            if strip.shape[0] < 4 or strip.shape[1] < 8:
                q.text, q.prob = '', 0.05
                return
            fg, bg = self._colors(strip)
            q.fg_r, q.fg_g, q.fg_b = fg
            q.bg_r, q.bg_g, q.bg_b = bg
            async with sem:
                try:
                    txt = await asyncio.to_thread(self._post, self._crop(strip))
                except Exception as e:  # noqa: BLE001
                    self.logger.warning('strata OCR request failed: %s', e)
                    txt, ok = '', False
                else:
                    ok = True
            if txt.upper() in ('EMPTY', 'NO TEXT', 'N/A', ''):
                q.text, q.prob = '', 0.05
            else:
                q.text = txt
                q.prob = 0.99 if ok else 0.05
            if verbose:
                self.logger.info(f'prob: {q.prob} {q.text}')

        await asyncio.gather(*(one(q, d) for q, d in quads))
        return textlines
