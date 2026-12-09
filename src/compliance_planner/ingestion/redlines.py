import pymupdf


def _is_colored_strikethrough(color: tuple[float, ...] | list[float] | None) -> bool:
    if not color or len(color) < 3:
        return False
    r, g, b = color[0], color[1], color[2]
    if abs(r - g) < 0.02 and abs(g - b) < 0.02:
        return False
    if r < 0.02 and g < 0.02 and b > 0.95:
        return False
    return True


def strikethrough_rects(page: pymupdf.Page) -> list[pymupdf.Rect]:
    rects: list[pymupdf.Rect] = []
    for dr in page.get_drawings():
        col = dr.get("color") or dr.get("fill")
        r = dr["rect"]
        if 0 <= r.height <= 3.5 and r.width > 2 and _is_colored_strikethrough(col):
            rects.append(r)
    return rects


def is_char_struck(bbox: tuple[float, float, float, float], rects: list[pymupdf.Rect]) -> bool:
    if not rects:
        return False
    cx0, cy0, cx1, cy1 = bbox
    ch_h = cy1 - cy0
    cx = (cx0 + cx1) * 0.5
    return any(
        r.x0 - 1.0 <= cx <= r.x1 + 1.0
        and (cy0 + 0.25 * ch_h) <= (r.y0 + r.y1) * 0.5 <= (cy0 + 0.72 * ch_h)
        for r in rects
    )
