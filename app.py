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
        patterns = "\n".join(f"- **{p}** (books say: {MEANING[p]})" for p in r["patterns"])
        warning = f"> **Warning:** {model.warning()}\n\n" if model.warning() else ""
        text = (f"# {r['zone']}\n{warning}"
                f"Direction for the next {model.cfg.horizon} candles. Score **{r['score']:.3f}** "
                f"(SELL at {model.zones['sell']:.3f} or lower, BUY at {model.zones['buy']:.3f} or higher).\n\n"
                f"**Track record.** {r['track_record']}\n\n"
                f"**Named patterns on the last candles**\n\n{patterns or 'None.'}\n\n*{NOTE}*")
        return text, r["found_image"], r["model_image"], r["heat_image"]

    with gr.Blocks(title="CandleVision") as page:
        gr.Markdown(f"# CandleVision\nUpload a candlestick screenshot with at least {model.cfg.window} candles. "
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
                text = gr.Markdown()
                found = gr.Image(label="Check this first: orange boxes must match the last candles")
                with gr.Row():
                    seen = gr.Image(label="What the model sees")
                    heat = gr.Image(label="Where it looks (bright = important)")
        button.click(run, [image, colour], [text, found, seen, heat])
    return page


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/my_model.pt")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    build(a.model).launch(share=a.share)
