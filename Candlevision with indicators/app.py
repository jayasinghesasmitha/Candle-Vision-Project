"""A small web page for the model: upload a screenshot, get the zone.

    python app.py --model models/my_model.pt            # on your computer
    python app.py --model models/my_model.pt --share    # on Colab or Kaggle, gives a public link
"""
import argparse
from pathlib import Path

import gradio as gr

from candlevision.patterns import MEANING
from candlevision.predict import Predictor
from candlevision.screenshot import ChartError

NOTE = "For learning only. This is not financial advice, and past results do not promise future results."


def build(model_path):
    model = Predictor(model_path)

    def run(image, up_colour):
        if image is None:
            raise gr.Error("Upload or paste a chart image first.")
        try:
            r = model(image, up_colour)
        except ChartError as err:
            raise gr.Error(str(err))
        if r["patterns"]:
            lines = "\n".join(f"- **{p}** (books say: {MEANING[p]}): {model.pattern_record(p)}." for p in r["patterns"])
            top = f"# {', '.join(r['patterns'])}\n## Textbook signal: {r['signal']}\n{lines}"
        else:
            top = "# No pattern on the newest candle\nEarlier patterns are labelled on the chart."
        top += "\n\nThe textbook signal is what trading books teach. It is not a forecast."
        warning = f"**{model.warning()}** " if model.warning() else ""
        ai = (f"## AI prediction, next {model.cfg.horizon} candles: {r['zone']}\n{warning}Score {r['score']:.3f} for the next "
              f"{model.cfg.horizon} candles (SELL at {model.zones['sell']:.3f} or lower, BUY at "
              f"{model.zones['buy']:.3f} or higher). {r['track_record']}\n\n*{NOTE}*")
        rows = [[f"{(k := len(r['history']) - 1 - i)} candle{'s' if k > 1 else ''} ago" if i < len(r["history"]) - 1 else "newest", p, MEANING[p]]
                for i, names in reversed(list(enumerate(r["history"]))) for p in names or [] if MEANING[p] != "none"]
        ind_rows, ind_text = model.indicator_view(r["chart"].ohlc)
        return top, r["pattern_image"], rows, ai, ind_rows, ind_text, r["found_image"], r["model_image"], r["heat_image"]

    with gr.Blocks(title="CandleVision") as page:
        gr.Markdown(f"# CandleVision\nUpload a candlestick screenshot with at least {model.cfg.window} candles (40 to 45 is best, the indicators need 40). "
                    "Use filled green/red candles and hide indicators and volume.")
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="numpy", label="Chart screenshot", sources=["upload", "clipboard"])
                colour = gr.Radio(["auto", "green", "blue", "red"], value="auto", label="Colour of rising candles")
                button = gr.Button("Read chart", variant="primary")
                samples = sorted(str(p) for p in (Path(__file__).parent / "samples").glob("*.png"))
                if samples:
                    gr.Examples([[s] for s in samples], inputs=[image])
            with gr.Column():
                ai = gr.Markdown()
                top = gr.Markdown()
                table = gr.Dataframe(headers=["When", "Pattern", "Books say"], label="All patterns on this chart",
                                     interactive=False)
        labelled = gr.Image(label="Patterns on your chart (green = books say up, red = down, grey dot = Doji)")
        gr.Markdown("## Indicators")
        ind_text = gr.Markdown()
        ind_table = gr.Dataframe(headers=["Indicator", "Value", "Meaning"], interactive=False)
        with gr.Accordion("Reading check and what the AI sees", open=False):
            found = gr.Image(label="Reading check: every box must fit its candle")
            with gr.Row():
                seen = gr.Image(label="What the AI sees")
                heat = gr.Image(label="Where it looks (bright = important)")
        button.click(run, [image, colour], [top, labelled, table, ai, ind_table, ind_text, found, seen, heat])
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/my_model.pt")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.model).launch(share=a.share)
