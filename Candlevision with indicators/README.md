# CandleVision

Upload a candlestick chart image. The app:

1. finds and labels 17 candlestick patterns on it (97% right on zoomed-in test charts),
2. shows the textbook **BUY** or **SELL** signal of the newest pattern,
3. shows what price really did after that pattern in the past,
4. gives the opinion of a neural network about the next 5 candles,
5. calculates RSI, MACD, Bollinger, moving averages and more from the picture, with a second model trained on them.

Naming a pattern is reliable. Predicting the price is not: see [results and limits](docs/4_RESULTS_AND_LIMITS.md).

You do not need a dataset. The program downloads price history, draws the chart images itself, and takes the correct answers from what happened next.

## Start here

1. Upload `notebooks/CandleVision_Train.ipynb` to Google Colab or Kaggle.
2. Turn on the GPU (on Kaggle, also turn on Internet).
3. Run the cells from top to bottom and give it this zip when it asks.

Full instructions: [docs/1_STEP_BY_STEP.md](docs/1_STEP_BY_STEP.md)

## Documents

| File | Read it when |
|---|---|
| [1_STEP_BY_STEP](docs/1_STEP_BY_STEP.md) | you want to run it |
| [2_ML_CONCEPTS](docs/2_ML_CONCEPTS.md) | you want to understand the ideas |
| [3_CODE_TOUR](docs/3_CODE_TOUR.md) | you want to read or change the code |
| [4_RESULTS_AND_LIMITS](docs/4_RESULTS_AND_LIMITS.md) | **before you trust any prediction** |
| [5_EXPERIMENTS](docs/5_EXPERIMENTS.md) | you want to improve it and learn |

## Commands

```bash
python tests/test_all.py                                  # check that everything works
python -m candlevision.data --source yahoo                # 1. get prices
python -m candlevision.patterns                           # 2. does price obey the patterns?
python -m candlevision.pattern_test --zoomed              #    are patterns named correctly from a picture?
python -m candlevision.train --epochs 15 --ensemble 3     # 3. train
python -m candlevision.evaluate                           # 4. honest test
python -m candlevision.indicator_model                    #    train and test the indicator model (no GPU)
python -m candlevision.predict my_chart.png               # 5. one image
python app.py                                             # 6. web page
```

`models/demo_model.pt` is a small trained model, so you can open the app at once: `python app.py --model models/demo_model.pt`. It did not beat guessing in its test. It is there to show the app, not to trade.

## Warning

This is a learning project, not financial advice. Do not trade real money with it.
