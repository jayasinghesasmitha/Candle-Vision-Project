# Code tour

## The big picture

```
TRAINING
  data.py            dataset.py              render.py        train.py            evaluate.py
  price history  ->  windows + labels    ->  images       ->  CNN learns      ->  honest score
                     split by time           (on the GPU)     my_model.pt         on newest data

USING IT
  your image     ->  screenshot.py       ->  render.py    ->  model.py        ->  BUY / SELL / NO CLEAR SIGNAL
                     measures the candles    same drawing     score 0 to 1        + its track record
                                                              patterns.py     ->  named patterns
```

## Files, in the order you should read them

| File | Job |
|---|---|
| `candlevision/config.py` | All settings and the market lists |
| `candlevision/data.py` | Downloads prices, or makes fake ones for testing |
| `candlevision/dataset.py` | Cuts windows, makes labels, splits by time |
| `candlevision/render.py` | Draws candles as small images |
| `candlevision/model.py` | The CNN and ResNet-18, saving and loading |
| `candlevision/train.py` | The training loop |
| `candlevision/evaluate.py` | Test results, baselines, charts |
| `candlevision/patterns.py` | 17 textbook patterns as rules, and a test of each one |
| `candlevision/pattern_test.py` | Tests how often patterns are named correctly from a picture |
| `candlevision/indicators.py` | 18 indicators, calculated from visible candles only |
| `candlevision/indicator_model.py` | Trains and tests a model on the indicators |
| `candlevision/screenshot.py` | Reads candles from a real screenshot |
| `candlevision/predict.py` | Puts it all together for one image |
| `candlevision/samples.py` | Draws fake screenshots for tests |
| `app.py` | The web page |
| `tests/test_all.py` | Automatic checks. Run them after every change |

## Design choices

**Why are there no image files?** 400,000 images would take hours to write and read. Drawing them on the GPU takes milliseconds per batch.

**Why 20 candles?** It is enough to show a trend and a pattern. The research paper that started this idea (see document 4) used 5, 20 and 60 days.

**Why BUY and SELL *zones* and not one cut at 0.5?** Scores near the middle carry almost no information. The strongest 20% of validation scores become the BUY zone and the weakest 20% the SELL zone. Everything else is "no clear signal".

**What exactly does BUY mean?** The score is among the highest ones the model gives. The app then shows how often such charts really rose on unseen data. BUY says nothing about how far the price moves, or about where to exit.

**Why do rules and the CNN both exist?** The CNN makes the prediction. The rules only give names you can recognise. They do not change the score.

## The model file
`my_model.pt` contains the settings, the weights of each model in the ensemble, the zone limits, and the test results. `evaluate.py` adds the test results, so always run it before you use the app.
