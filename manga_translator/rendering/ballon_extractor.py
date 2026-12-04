import cv2
from typing import Tuple, List
import numpy as np

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

def enlarge_window(rect, im_w, im_h, ratio=2.5, aspect_ratio=1.0) -> List:
    assert ratio > 1.0
    
    x1, y1, x2, y2 = rect
    w = x2 - x1
    h = y2 - y1

    if w <= 0 or h <= 0:
        return [0, 0, 0, 0]

    # https://numpy.org/doc/stable/reference/generated/numpy.roots.html
    coeff = [aspect_ratio, w+h*aspect_ratio, (1-ratio)*w*h]
    roots = np.roots(coeff)
    roots.sort()
    delta = int(round(roots[-1] / 2))
    delta_w = int(delta * aspect_ratio)
    delta_w = min(x1, im_w - x2, delta_w)
    delta = min(y1, im_h - y2, delta)
    rect = np.array([x1-delta_w, y1-delta, x2+delta_w, y2+delta], dtype=np.int64)
    rect[::2] = np.clip(rect[::2], 0, im_w - 1)
    rect[1::2] = np.clip(rect[1::2], 0, im_h - 1)
    return rect.tolist()


def _canny_ballon_mask(img: np.ndarray) -> np.ndarray:
    """Original contour/floodFill balloon extraction, native scale.

    NOTE: when no contour candidate qualifies, the trailing floodFill math
    makes this return a mask covering the ENTIRE window — the caller must
    validate coverage/area before trusting the result.
    """
    h, w = img.shape[0], img.shape[1]
    img_area = h * w
    kernel = np.ones((3,3), np.uint8)
    difres = 10
    seedpnt = (int(w/2), int(h/2))

    cpimg = cv2.GaussianBlur(img, (3,3), cv2.BORDER_DEFAULT)
    detected_edges = cv2.Canny(cpimg, 70, 140, L2gradient=True, apertureSize=3)
    cv2.rectangle(detected_edges, (0, 0), (w-1, h-1), WHITE, 1, cv2.LINE_8)
    cons, hiers = cv2.findContours(detected_edges, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.rectangle(detected_edges, (0, 0), (w-1, h-1), BLACK, 1, cv2.LINE_8)

    ballon_mask = np.zeros((h, w), np.uint8)
    min_retval = np.inf
    mask = np.zeros((h, w), np.uint8)
    for i in range(len(cons)):
        rect = cv2.boundingRect(cons[i])
        if rect[2]*rect[3] < img_area*0.4:
            continue

        mask = cv2.drawContours(mask, cons, i, (255), 2)
        cpmask = np.copy(mask)
        cv2.rectangle(mask, (0, 0), (w-1, h-1), WHITE, 1, cv2.LINE_8)
        retval, _, _, rect = cv2.floodFill(cpmask, mask=None, seedPoint=seedpnt, flags=4, newVal=(127), loDiff=(difres, difres, difres), upDiff=(difres, difres, difres))

        if retval <= img_area * 0.3:
            mask = cv2.drawContours(mask, cons, i, (0), 2)
        if retval < min_retval and retval > img_area * 0.3:
            min_retval = retval
            ballon_mask = cpmask

    ballon_mask = 127 - ballon_mask
    ballon_mask = cv2.dilate(ballon_mask, kernel,iterations = 1)
    ballon_area, _, _, rect = cv2.floodFill(ballon_mask, mask=None, seedPoint=seedpnt, flags=4, newVal=(30), loDiff=(difres, difres, difres), upDiff=(difres, difres, difres))
    ballon_mask = 30 - ballon_mask    
    retval, ballon_mask = cv2.threshold(ballon_mask, 1, 255, cv2.THRESH_BINARY)
    ballon_mask = cv2.bitwise_not(ballon_mask, ballon_mask)

    box_kernel = int(np.sqrt(ballon_area) / 30) if ballon_area else 0
    if box_kernel > 1:
        box_kernel = np.ones((box_kernel,box_kernel),np.uint8)
        ballon_mask = cv2.dilate(ballon_mask, box_kernel, iterations = 1)
        ballon_mask = cv2.erode(ballon_mask, box_kernel, iterations = 1)

    return ballon_mask


def _white_fill_ballon_mask(img: np.ndarray, ox: int, oy: int, ow: int, oh: int) -> np.ndarray:
    """Fallback extractor: bubble interiors are near-white. Take the connected
    near-white component that dominates the OCR rect, fill its holes (original
    text / SFX strokes inside the bubble), and reject leaks into the white
    page background. Returns 0 when no plausible component is found."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    rect_area = max(1, ow * oh)
    for th in (235, 215, 195, 175):
        bw = np.where(gray >= th, 255, 0).astype(np.uint8)
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=4)
        if num <= 1:
            continue
        sub = labels[max(0, oy):oy + oh, max(0, ox):ox + ow].ravel()
        sub = sub[sub > 0]
        if sub.size == 0:
            continue
        lab = int(np.bincount(sub).argmax())
        comp = np.where(labels == lab, 255, 0).astype(np.uint8)
        # fill holes: black original text / SFX inside the bubble
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        comp = np.zeros_like(comp)
        cv2.drawContours(comp, cnts, -1, 255, -1)
        area = int((comp > 0).sum())
        if area < 0.8 * rect_area:
            continue
        # leak check: component touching all four window sides and much larger
        # than the rect is probably the white background bleeding through a
        # gap in the outline
        if area > 4.5 * rect_area and (comp[:, 0] > 0).any() and (comp[:, -1] > 0).any() \
                and (comp[0, :] > 0).any() and (comp[-1, :] > 0).any():
            continue
        return comp
    return None


def extract_ballon_region(img: np.ndarray, ballon_rect: List, enlarge_ratio=1, verbose=False) -> Tuple[np.ndarray, List]:
    """Extract the balloon mask for a text region.

    Returns (mask, window_xyxy); the mask is sized to the window crop it was
    computed on (nonzero = bubble interior).

    Robustness strategy over the original single-shot Canny+floodFill:
      1. validate each candidate mask by how well it covers the OCR text rect
         (the bubble must contain the original text) and reject all-window
         leaks;
      2. on failure, retry with progressively larger context windows so
         bubble outlines can close;
      3. second opinion via near-white connected-component fill;
      4. last resort: rect-only mask — guarantees contained text (at worst
         under-filled), never text spilling onto the artwork.
    """
    x1, y1, x2, y2 = ballon_rect[0], ballon_rect[1], ballon_rect[2] + ballon_rect[0], ballon_rect[3] + ballon_rect[1]
    ow, oh = x2 - x1, y2 - y1
    if ow <= 0 or oh <= 0:
        return np.zeros((1, 1), np.uint8), [x1, y1, x2, y2]
    rect_area = ow * oh
    im_h, im_w = img.shape[:2]

    ratios = [enlarge_ratio]
    if enlarge_ratio * 2 <= 8:
        ratios.append(enlarge_ratio * 2)
    if enlarge_ratio * 3 <= 9:
        ratios.append(enlarge_ratio * 3)

    # all non-leaky candidates with full rect coverage; larger = captured more
    # of the real bubble, so prefer the largest at the end
    candidates = []
    best = None  # (coverage, mask, window_xyxy)
    first_window = None
    for r in ratios:
        if r > 1:
            # square-ish retry windows: the narrow rect of vertical-JP text
            # in a wide cloud bubble must be able to see the whole outline
            wx1, wy1, wx2, wy2 = enlarge_window([x1, y1, x2, y2], im_w, im_h, r, aspect_ratio=1.0)
        else:
            wx1, wy1, wx2, wy2 = x1, y1, x2, y2
        if first_window is None:
            first_window = [wx1, wy1, wx2, wy2]
        win = img[wy1:wy2, wx1:wx2]
        if win.size == 0:
            continue
        ox, oy = x1 - wx1, y1 - wy1

        def consider(m, tag, win_shape):
            nonlocal best
            cov = float((m[oy:oy + oh, ox:ox + ow] > 0).mean())
            area = int((m > 0).sum())
            leak = area > max(12 * rect_area, 0.8 * win_shape[0] * win_shape[1])
            if verbose:
                print(f'[ballon-extract] {tag} r={r} cov={cov:.2f} area={area} rect_area={rect_area} leak={leak}')
            if cov >= 0.9 and not leak:
                candidates.append((area, m, [wx1, wy1, wx2, wy2]))
            if not leak and (best is None or cov > best[0]):
                best = (cov, m, [wx1, wy1, wx2, wy2])

        consider(_canny_ballon_mask(win.copy()), 'canny', win.shape[:2])

        m2 = _white_fill_ballon_mask(win, ox, oy, ow, oh)
        if m2 is not None:
            # reclaim a bit of margin: the near-white component can bleed a
            # couple of px onto the bubble outline itself
            m2 = cv2.erode(m2, np.ones((3, 3), np.uint8), iterations=1)
            consider(m2, 'white', win.shape[:2])

    if candidates:
        # widest captured bubble wins (better fill); leaks already excluded
        area, m, winxy = max(candidates, key=lambda c: c[0])
        return m, winxy

    if best is not None and best[0] >= 0.5:
        return best[1], best[2]

    # Safe fallback: mask = OCR text rect itself (original text was inside it,
    # so rendering inside it cannot spill onto the artwork).
    wx1, wy1, wx2, wy2 = first_window
    fh, fw = wy2 - wy1, wx2 - wx1
    m = np.zeros((fh, fw), np.uint8)
    m[y1 - wy1:y1 - wy1 + oh, x1 - wx1:x1 - wx1 + ow] = 255
    return m, first_window
