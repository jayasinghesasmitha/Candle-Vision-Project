"""Read the candles out of a chart screenshot with classic image processing (no AI needed here).

A model trained on clean drawings fails on real screenshots, because fonts, grids, colours and sizes
are different. So we first measure every candle in the screenshot, then redraw them in our own style.

Works with: two-colour candles (green/red, teal/red, or blue/red) on a light or dark background.
Does not work with: black-and-white or hollow candles, Heikin Ashi, line charts, photos of a screen.
"""
from dataclasses import dataclass

import cv2
import numpy as np


class ChartError(ValueError):
    """The picture could not be read. The message tells the user what to change."""


@dataclass
class Chart:
    ohlc: np.ndarray    # (candles, 4), open high low close, in pixels above the image bottom (not real prices)
    boxes: np.ndarray   # (candles, 4), x0 y0 x1 y1 in the image
    image: np.ndarray   # the RGB image the boxes refer to


# Hue ranges in OpenCV units (0 to 179).
HUES = {"red": [(0, 14), (165, 179)], "green": [(35, 98)], "blue": [(99, 130)]}


def _colour_mask(rgb, hsv, ranges):
    """Pixels of one candle colour. Finds the most vivid common colour in the hue range, then its neighbours."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    hue_ok = np.zeros(h.shape, bool)
    for a, b in ranges:
        hue_ok |= (h >= a) & (h <= b)
    hue_ok &= (s > 70) & (v > 70)
    pixels = rgb[hue_ok]
    if len(pixels) < 30:
        return None
    # Group similar colours together and count them.
    codes = pixels.astype(np.int32) // 12
    codes = codes[:, 0] * 10000 + codes[:, 1] * 100 + codes[:, 2]
    values, inverse, counts = np.unique(codes, return_inverse=True, return_counts=True)
    # Volume bars are often a pale copy of the candle colour. Prefer the more vivid colour.
    best, best_score = None, -1
    for k in np.argsort(-counts)[:8]:
        if counts[k] < 0.12 * counts.max():
            continue
        colour = np.median(pixels[inverse == k], axis=0)
        chroma = colour.max() - colour.min()
        score = chroma * counts[k] ** 0.25
        if score > best_score:
            best, best_score = colour, score
    dist = np.abs(rgb.astype(np.int32) - best).max(axis=2)
    return hue_ok & (dist < 60), best


def _soft_mask(rgb, colour):
    """Pixels that are a mix of the background and the candle colour.
    Thin wicks look pale in many screenshots, because the app or the browser smooths them."""
    small = rgb[::4, ::4].reshape(-1, 3).astype(np.int32) // 8
    codes, counts = np.unique(small[:, 0] * 1024 + small[:, 1] * 32 + small[:, 2], return_counts=True)
    c = codes[counts.argmax()]
    background = np.array([c // 1024, c // 32 % 32, c % 32]) * 8.0 + 4
    line = colour - background
    diff = rgb.astype(np.float32) - background.astype(np.float32)
    share = diff @ (line / (line @ line)).astype(np.float32)          # 0 = background, 1 = candle colour
    rest = np.abs(diff - share[..., None] * line.astype(np.float32)).max(axis=2)
    # Grid lines are grey. A pale wick is still colourful, so ask for part of the candle's colourfulness.
    vivid = rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2)
    return (share > 0.3) & (share < 1.3) & (rest < 40) & (vivid > 0.6 * share * (colour.max() - colour.min()))


def _extend_wicks(candle, soft, scale):
    """Walk up and down from the candle and follow a thin line of the same colour, also if it is pale."""
    x0, x1, w = candle["x0"], candle["x1"], candle["w"]
    for step in (-1, 1):
        y = candle["y0"] - 1 if step < 0 else candle["y1"]
        end, missed, found = None, 0, 0
        while 0 <= y < len(soft) and missed <= 3 * scale:      # a grid or price line may cut the wick
            row = np.flatnonzero(soft[y, x0:x1])
            thin = 0 < len(row) <= max(0.5 * w, 2 * scale) and abs(row.mean() + 0.5 - w / 2) <= 0.2 * w + scale
            if thin:
                end, missed, found = y, 0, found + 1
            else:
                missed += 1
            y += step
        if end is None or found < 2:
            continue
        extra = (candle["y0"] - end) if step < 0 else (end + 1 - candle["y1"])
        rows = np.ones(extra)
        if step < 0:
            candle["rows"] = np.concatenate([rows, candle["rows"]])
            candle["y0"] = end
        else:
            candle["rows"] = np.concatenate([candle["rows"], rows])
            candle["y1"] = end + 1
        candle["h"] = candle["y1"] - candle["y0"]


def _pieces(mask, is_up):
    """Connected blobs of one colour -> list of dicts."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area >= 3:
            out.append(dict(x0=x, y0=y, x1=x + w, y1=y + h, w=w, h=h, fill=area / (w * h), up=is_up,
                            rows=(labels[y:y + h, x:x + w] == k).sum(axis=1)))
    return out


def _join(a, b):
    """Join two parts of one candle that a grid line or price line cut in half."""
    top, bottom = (a, b) if a["y0"] < b["y0"] else (b, a)
    gap = max(0, bottom["y0"] - top["y1"])
    middle = np.full(gap, min(top["rows"][-1], bottom["rows"][0]))
    j = dict(top)
    j["rows"] = np.concatenate([top["rows"], middle, bottom["rows"]])
    j["y1"] = bottom["y1"]
    j["x0"], j["x1"] = min(a["x0"], b["x0"]), max(a["x1"], b["x1"])
    j["w"], j["h"] = j["x1"] - j["x0"], j["y1"] - j["y0"]
    return j


def read_chart(rgb, min_candles=20, up_colour="auto"):
    """RGB uint8 image -> Chart. up_colour: "auto", "green", "blue" or "red" (red = rising, used in China and Japan)."""
    rgb = np.asarray(rgb)[..., :3].astype(np.uint8)
    # Thin candles in small pictures are easier to measure after enlarging.
    scale = 2 if rgb.shape[1] < 900 else 1
    if scale > 1:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    found = {name: _colour_mask(rgb, hsv, r) for name, r in HUES.items()}
    masks = {k: v[0] if v else None for k, v in found.items()}
    red = masks["red"]
    others = {k: masks[k] for k in ("green", "blue") if masks[k] is not None}
    if red is None or not others:
        raise ChartError("I could not find two candle colours. Use green/red or blue/red filled candles.")
    if up_colour in others:
        other = up_colour
    else:
        other = max(others, key=lambda k: others[k].sum())
    red_is_up = up_colour == "red"

    parts = _pieces(red, red_is_up) + _pieces(others[other], not red_is_up)
    parts = [p for p in parts if p["w"] >= 2 * scale]
    if len(parts) < 5:
        raise ChartError("I found almost no candles. Zoom in, or take a sharper screenshot.")

    # Body width: the most common width among the wider blobs.
    widths = np.array([p["w"] for p in parts])
    tall = np.array([p["h"] >= 3 * scale for p in parts])
    typical = np.median(widths[tall]) if tall.sum() >= 5 else np.median(widths)
    # Wide solid blocks are price labels and buttons. Very narrow ones are text or cut wicks.
    parts = [p for p in parts if p["w"] <= 1.7 * typical + 1]
    bodies = [p for p in parts if p["w"] >= 0.6 * typical]

    # Blobs that share the same column belong together (cut candle) or are candle + volume bar.
    bodies.sort(key=lambda p: (p["x0"] + p["x1"]) / 2)
    columns = []
    for p in bodies:
        if columns and abs((p["x0"] + p["x1"]) - (columns[-1][0]["x0"] + columns[-1][0]["x1"])) / 2 < 0.5 * typical:
            columns[-1].append(p)
        else:
            columns.append([p])
    candles = []
    for col in columns:
        col.sort(key=lambda p: p["y0"])
        cur = col[0]
        for p in col[1:]:
            if p["up"] == cur["up"] and p["y0"] - cur["y1"] <= 4 * scale:
                cur = _join(cur, p)
            # Anything lower down is a volume bar, so ignore it.
        candles.append(cur)

    # Wicks cut away from their body by a grid line: narrow blobs right above or below a candle.
    wicks = [p for p in _pieces(red, red_is_up) + _pieces(others[other], not red_is_up)
             if p["w"] < 0.6 * typical and p["h"] >= 2]
    for c in candles:
        for _ in range(3):
            for p in wicks:
                same_column = p["x0"] >= c["x0"] - 1 and p["x1"] <= c["x1"] + 1
                if same_column and p["up"] == c["up"]:
                    if 0 <= c["y0"] - p["y1"] <= 4 * scale or 0 <= p["y0"] - c["y1"] <= 4 * scale:
                        c.update(_join(c, p))

    soft = {red_is_up: _soft_mask(rgb, found["red"][1]), not red_is_up: _soft_mask(rgb, found[other][1])}
    for c in candles:
        _extend_wicks(c, soft[c["up"]], scale)

    candles = _drop_outside(candles)
    pale = [p for up, m in soft.items() for p in _pieces(m, up) if p["w"] <= 1.7 * typical + 1
            and candles[0]["x1"] < p["x0"] and p["x1"] < candles[-1]["x0"]]    # only gaps inside the chart
    candles = _add_thin_candles(candles, wicks + pale)
    if len(candles) < min_candles:
        raise ChartError(f"I can read only {len(candles)} candles, but the model needs {min_candles}. "
                         f"Show more candles, and leave a small gap between them.")

    height = rgb.shape[0]
    ohlc, boxes = [], []
    for c in candles:
        body_rows = np.flatnonzero(c["rows"] >= 0.6 * c["w"])
        body_top = c["y0"] + body_rows[0]
        body_bottom = c["y0"] + body_rows[-1] + 1
        high, low = height - c["y0"], height - c["y1"]
        top, bottom = height - body_top, height - body_bottom
        ohlc.append((bottom, high, low, top) if c["up"] else (top, high, low, bottom))
        boxes.append((c["x0"], c["y0"], c["x1"], c["y1"]))
    ohlc = np.array(ohlc, np.float32)
    wick = (ohlc[:, 1] - ohlc[:, 2]) - np.abs(ohlc[:, 0] - ohlc[:, 3])
    if (wick <= 2 * scale).mean() > 0.6:
        # Better to stop than to give a confident answer from a wrong reading.
        raise ChartError("Most candles seem to have no wicks. Your chart probably draws wicks in grey or black. "
                         "Set the wick colour to the same colour as the body, then take a new screenshot.")
    return Chart(ohlc, np.array(boxes, int), rgb)


def _drop_outside(candles):
    """Keep the longest run of evenly spaced candles. Removes logos and labels far from the chart."""
    if len(candles) < 3:
        return candles
    centre = np.array([(c["x0"] + c["x1"]) / 2 for c in candles])
    gaps = np.diff(centre)
    pitch = np.median(gaps)
    cuts = np.flatnonzero(gaps > 4.5 * pitch) + 1     # weekends or missing candles are fine, big jumps are not
    groups = np.split(np.arange(len(candles)), cuts)
    longest = max(groups, key=len)
    return [candles[i] for i in longest]


def _add_thin_candles(candles, wicks):
    """A candle that opened and closed at the same price can look like a bare wick. Find it by its position:
    its centre must sit where the regular spacing says a candle is missing."""
    if len(candles) < 5:
        return candles
    centre = np.array([(c["x0"] + c["x1"]) / 2 for c in candles])
    pitch = np.median(np.diff(centre))
    top, bottom = min(c["y0"] for c in candles), max(c["y1"] for c in candles)
    reach = 0.25 * (bottom - top)
    columns = {}
    for p in wicks:
        x = (p["x0"] + p["x1"]) / 2
        near = np.abs(centre - x)
        k = int(near.argmin())
        steps = near[k] / pitch
        neighbour = candles[k]
        close_by = p["y0"] < neighbour["y1"] + reach and p["y1"] > neighbour["y0"] - reach
        if 0.75 < steps < 1.25 and close_by and p["h"] >= 3:
            slot = round((x - centre[0]) / pitch)
            if slot not in columns or p["h"] > columns[slot]["h"]:
                columns[slot] = p
    for p in columns.values():
        rows = np.zeros(p["h"])
        rows[int(np.argmax(p["rows"])) if p["rows"].max() > p["rows"].min() else p["h"] // 2] = p["w"]
        p["rows"] = rows
    return sorted(candles + list(columns.values()), key=lambda c: c["x0"] + c["x1"])


def draw_boxes(chart, window):
    """Picture that shows which candles were found (grey) and which ones the model uses (orange)."""
    img = chart.image.copy()
    for k, (x0, y0, x1, y1) in enumerate(chart.boxes):
        used = k >= len(chart.boxes) - window
        cv2.rectangle(img, (x0 - 2, y0 - 2), (x1 + 1, y1 + 1), (255, 140, 0) if used else (150, 150, 150),
                      2 if used else 1)
    return img


SHORT = {"Doji": "Doji", "Hammer": "Hammer", "Hanging Man": "Hang Man", "Shooting Star": "Shoot Star",
         "Inverted Hammer": "Inv Hammer", "Bullish Marubozu": "Bull Maru", "Bearish Marubozu": "Bear Maru",
         "Bullish Engulfing": "Bull Engulf", "Bearish Engulfing": "Bear Engulf", "Bullish Harami": "Bull Harami",
         "Bearish Harami": "Bear Harami", "Piercing Line": "Piercing", "Dark Cloud Cover": "Dark Cloud",
         "Morning Star": "Morning Star", "Evening Star": "Evening Star", "Three White Soldiers": "3 Soldiers",
         "Three Black Crows": "3 Crows"}


def draw_patterns(chart, names_per_candle, meaning):
    """The chart with every pattern labelled: green text = books say up, red = down. Doji only gets a dot."""
    img = chart.image.copy()
    height, width = img.shape[:2]
    dark = img.mean() < 110
    paint = {"up": (60, 220, 140) if dark else (0, 120, 60), "down": (255, 110, 110) if dark else (190, 0, 30)}
    size = max(0.38, width / 3200)
    taken = []
    for (x0, y0, x1, y1), names in zip(chart.boxes, names_per_candle):
        x = int(x0 + x1) // 2
        for name in names or []:
            if meaning[name] == "none":
                cv2.circle(img, (x, int(y0) - 7), 3, (150, 150, 150), -1, cv2.LINE_AA)
                continue
            up = meaning[name] == "up"
            (w, h), _ = cv2.getTextSize(SHORT[name], cv2.FONT_HERSHEY_SIMPLEX, size, 1)
            tx = int(np.clip(x - w // 2, 2, width - w - 2))
            # Up patterns go below the candle and down patterns above it. Move away until there is free space.
            step = (h + 5) * (1 if up else -1)
            ty = int(y1) + h + 8 if up else int(y0) - 8
            while any(tx < b[2] and tx + w > b[0] and ty - h < b[3] and ty > b[1] for b in taken):
                ty += step
            ty = int(np.clip(ty, h + 2, height - 3))
            taken.append((tx - 3, ty - h - 2, tx + w + 3, ty + 2))
            cv2.line(img, (x, int(y1) + 2 if up else int(y0) - 2), (x, ty - h if up else ty + 2), paint[meaning[name]], 1)
            cv2.putText(img, SHORT[name], (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, size, paint[meaning[name]], 1, cv2.LINE_AA)
    return img
