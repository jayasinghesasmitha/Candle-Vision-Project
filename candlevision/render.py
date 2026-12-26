"""Step 3: turn candles into images.

The same function draws the training images and the image made from your screenshot,
so the model always sees the same drawing style.
"""
import torch


def render(ohlc, img_height=64, candle_px=4):
    """(batch, candles, 4) prices -> (batch, 3, height, candles * candle_px) images with values 0 or 1.

    Red channel = falling candles, green channel = rising candles, blue channel is empty.
    Works on the GPU, a full batch at a time, so no image files are needed.
    """
    o, h, l, c = ohlc.unbind(-1)
    top = h.amax(1, keepdim=True)
    size = (top - l.amin(1, keepdim=True)).clamp_min(1e-12)

    def to_row(price):   # highest price -> row 0, lowest price -> last row
        return ((top - price) / size * (img_height - 1)).round().unsqueeze(1)

    rows = torch.arange(img_height, device=ohlc.device, dtype=ohlc.dtype).view(1, -1, 1)
    yo, yh, yl, yc = map(to_row, (o, h, l, c))
    wick = (rows >= yh) & (rows <= yl)                                   # (batch, height, candles)
    body = (rows >= torch.minimum(yo, yc)) & (rows <= torch.maximum(yo, yc))

    body_px = candle_px - 1
    cols = [wick if i == body_px // 2 else body for i in range(body_px)]
    cols.append(torch.zeros_like(body))                                  # gap between candles
    shape = torch.stack(cols, -1)                                        # (batch, height, candles, candle_px)
    up = (c >= o).view(len(ohlc), 1, -1, 1)
    red = (shape & ~up).flatten(2)
    green = (shape & up).flatten(2)
    return torch.stack([red, green, torch.zeros_like(red)], 1).float()


def add_jitter(ohlc, amount):
    """Move each price a little, as reading a screenshot does. Keeps high and low valid."""
    if amount <= 0:
        return ohlc
    size = ohlc[..., 1].amax(1) - ohlc[..., 2].amin(1)
    x = ohlc + torch.randn_like(ohlc) * amount * size.view(-1, 1, 1)
    o, c = x[..., 0], x[..., 3]
    # Keep the colour of each candle: a screenshot never confuses red and green.
    up = ohlc[..., 3] >= ohlc[..., 0]
    lo, hi = torch.minimum(o, c), torch.maximum(o, c)
    o, c = torch.where(up, lo, hi), torch.where(up, hi, lo)
    return torch.stack([o, torch.maximum(x[..., 1], hi), torch.minimum(x[..., 2], lo), c], -1)
