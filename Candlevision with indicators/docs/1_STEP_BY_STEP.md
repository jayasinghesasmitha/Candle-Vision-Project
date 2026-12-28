# Step-by-step guide

You need a Google or Kaggle account and `candlevision-project.zip`. You do not need to install anything on your computer.

## Option A: Google Colab

1. Unzip the project on your computer. You need the notebook file inside `notebooks/`. Keep the zip too.
2. Open https://colab.research.google.com, choose **Upload**, and pick `CandleVision_Train.ipynb`.
3. Choose **Runtime > Change runtime type**, pick a GPU, and save.
4. Run the cells one by one with Shift + Enter. The first code cells ask for a file: choose `candlevision-project.zip`.
5. At the end, download `my_model.pt`. Colab deletes everything when the session ends.

## Option B: Kaggle

1. Open https://www.kaggle.com, choose **Create > New Notebook**, then **File > Import Notebook** and upload `CandleVision_Train.ipynb`.
2. In the right panel choose **Add Input > Upload** and upload `candlevision-project.zip` as a new private dataset.
3. In the right panel set **Accelerator** to a GPU and **Internet** to On. Kaggle asks you to verify your phone number once.
4. Run the cells one by one.
5. Press **Save Version** to keep the output files.

Menu names can change a little over time, but both sites keep the same ideas: runtime or accelerator, input, output.

## Option C: your own computer

```bash
cd candlevision-project
pip install -r requirements.txt
python tests/test_all.py
python -m candlevision.data --source yahoo --universe stocks
python -m candlevision.train --epochs 15 --ensemble 3
python -m candlevision.evaluate
python app.py
```

Without a GPU, add `--stride 3 --ensemble 1 --epochs 6` to the train command.

## Try it before you train

The zip has a small model that is already trained:

```bash
python app.py --model models/demo_model.pt
```

## How to take a good screenshot

The program measures the candles in your picture, so the picture must be clear.

- Use normal candles, filled, with two colours: green/red, teal/red or blue/red. TradingView's default colours work.
- Wicks must have the same colour as the bodies.
- Hide volume, moving averages and other indicators. Move the mouse away from the chart.
- **Zoom in: 40 to 45 candles on a full-screen chart is best.** The indicators need 40. The program can read up to about 100, but it names patterns less accurately. The newest candle must be visible on the right. The model uses the last 20.
- Use a real screenshot, not a photo of the screen.
- Use the timeframe you trained on. A model trained on daily candles knows nothing about 5-minute candles.
- **Always check the orange boxes in the result.** If they do not fit the candles, ignore the prediction.
- The last candle should be finished. A candle that is still moving changes its shape.

If red means "up" in your country or app, set the colour option to `red`.

## If something goes wrong

| Problem | What to do |
|---|---|
| `Yahoo returned nothing` or `Too Many Requests` | Yahoo is blocking the shared server. Wait, restart the session, or use `--source sp500`. |
| `CUDA out of memory` | Add `--batch-size 128`. |
| Training is very slow | The GPU is off. The first line of training must say `Device: cuda`. |
| `I could not find two candle colours` | Your chart is black and white, or uses hollow candles. Change the chart style. |
| `Most candles seem to have no wicks` | Set the wick colour to the body colour in your chart settings. |
| `The test split is empty` | Not enough history. Use more years or a bigger timeframe. |
| Result says "NOT better than guessing" | This is common and honest. Read `4_RESULTS_AND_LIMITS.md`. |

## Train on other markets

```bash
python -m candlevision.data --source yahoo --universe forex
python -m candlevision.data --source yahoo --universe crypto
python -m candlevision.data --source yahoo --tickers EURUSD=X GBPUSD=X --interval 60m
python -m candlevision.data --source csv --csv-dir my_csv_files
```

Your own CSV files need the columns `date, open, high, low, close`, one file per market. Yahoo gives only about 2 years of hourly data and 60 days of 15-minute data. That is usually too little for a small list of markets, so start with daily data.
