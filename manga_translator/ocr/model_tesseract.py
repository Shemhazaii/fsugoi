import os
import subprocess
import tempfile
from typing import List

import cv2
import numpy as np

from .common import OfflineOCR
from ..config import OcrConfig
from ..utils import Quadrilateral


class ModelTesseractOCR(OfflineOCR):
    """Latin-script OCR backend for Western comics / English source pages.

    manga-ocr hallucinates kana on DC/Marvel block lettering, so for en->xx
    jobs use Tesseract (system binary, 'eng' traineddata must be installed).
    Runs per textline crop with --psm 7; vertical strips are also tried at a
    90 deg rotation and the higher-confidence reading wins.
    """
    _MODEL_SUB_DIR = 'ocr'

    async def _load(self, device: str):
        import shutil
        if shutil.which('tesseract') is None:
            raise RuntimeError('tesseract binary not found on PATH')

    async def _unload(self):
        pass

    def _run_tesseract(self, img: np.ndarray) -> (str, float):
        """img: BGR crop. Try psm 7 and 6 on both binarized and grayscale
        preps; stylized uppercase comic fonts respond differently per variant.
        Returns the highest-confidence reading (text, conf 0..1)."""
        best_txt, best_conf = '', 0.0
        with tempfile.TemporaryDirectory() as td:
            for prep_tag, prepped in (('bin', img), ('gray', self._prep(img))):
                src = os.path.join(td, f'line_{prep_tag}.png')
                cv2.imwrite(src, prepped)
                for psm in ('7', '6'):
                    try:
                        proc = subprocess.run(
                            ['tesseract', src, 'stdout', '-l', 'eng', '--psm', psm],
                            capture_output=True, timeout=30)
                    except subprocess.TimeoutExpired:
                        continue
                    if proc.returncode != 0:
                        continue
                    txt = proc.stdout.decode('utf-8', 'replace').strip()
                    if not txt:
                        continue
                    proc2 = subprocess.run(
                        ['tesseract', src, 'stdout', '-l', 'eng', '--psm', psm, 'tsv'],
                        capture_output=True, timeout=30)
                    confs = []
                    for row in proc2.stdout.decode('utf-8', 'replace').splitlines()[1:]:
                        cols = row.split('\t')
                        if len(cols) > 10 and cols[11].strip():
                            try:
                                confs.append(float(cols[10]))
                            except ValueError:
                                pass
                    conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
                    if conf > best_conf:
                        best_txt, best_conf = txt, conf
        return best_txt, best_conf

    def _prep(self, strip: np.ndarray) -> np.ndarray:
        """Grayscale, upscale small lines, fix polarity (black on white)."""
        g = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        h = g.shape[0]
        if h < 40:
            s = 40.0 / max(8, h)
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # if most pixels are dark, the source is light text on dark -> invert
        if (bw < 128).mean() > 0.5:
            bw = 255 - bw
        g = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
        return g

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
        for q, d in list(self._generate_text_direction(textlines)):
            strip = q.get_transformed_region(image, 'h', 48)
            if strip.shape[0] < 4 or strip.shape[1] < 4:
                q.text = ''
                q.prob = 0.0
                continue
            text, conf = self._run_tesseract(self._prep(strip))
            if d == 'v':
                strip_v = q.get_transformed_region(image, 'v', 48)
                if strip_v.shape[0] >= 4 and strip_v.shape[1] >= 4:
                    text_v, conf_v = self._run_tesseract(self._prep(strip_v))
                    if conf_v > conf:
                        text, conf = text_v, conf_v
            fg, bg = self._colors(strip)
            q.text = text
            q.prob = max(0.05, conf)
            q.fg_r, q.fg_g, q.fg_b = fg
            q.bg_r, q.bg_g, q.bg_b = bg
            if verbose:
                self.logger.info(f'prob: {conf:.2f} {text} fg: {tuple(fg)} bg: {tuple(bg)}')
        return textlines
