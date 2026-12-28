# Results and limits

Read this before you trust any prediction.

## Two different questions

1. **Which pattern is in this picture?** The answer is already in the picture, so high accuracy is possible.
2. **Where will price go next?** The answer is not in the picture. Nobody can promise high accuracy.

### Question 1: naming the pattern

`python -m candlevision.pattern_test --charts 1000 --seed 2 --zoomed` (and `--seed 1` without `--zoomed`)

| 1,000 charts each, real stock prices | Zoomed in (30 to 40 candles, 1800 px wide) | Mixed sizes (30 to 80 candles) |
|---|---|---|
| Real patterns that were found | **97.7%** | 93.6% |
| Named patterns that were right | **97.4%** | 94.5% |

How it was tested: real prices were drawn as app-style charts. The program saw only the picture. Its answer was compared with the same pattern rules used on the real prices. So this measures *reading*, and "right" means "right by the rules in `patterns.py`". Books and websites define some patterns a little differently. The charts were drawn by this project, not taken from real apps.

### Question 2: the direction

The textbook signal (BUY or SELL) is what books say about the pattern. The app shows next to it how often price really rose after that pattern. For most patterns the difference from normal is small enough to be luck.

## What I measured for the AI direction model

These runs were done on a normal CPU with the code in this zip, one model each (no ensemble), and a smaller training set (`--stride 2` for the fake markets, `--stride 3` for the real one). All numbers are from the test period, which the model never saw.

| Test | AUC | 95% range | Balanced accuracy | Meaning |
|---|---|---|---|---|
| Fake market **with** a hidden pattern | 0.630 | 0.618 to 0.641 | 59.5% | The model finds a pattern when one exists |
| Fake market of **pure noise** | 0.500 | 0.487 to 0.512 | 49.7% | No leak: it does not invent skill |
| **Real** S&P 500 stocks, daily, 2013 to 2018 | 0.490 | 0.468 to 0.509 | 49.1% | **No better than guessing** |

On the hidden-pattern market, the CNN also beat logistic regression (AUC 0.602).

The third line is the important one. The tool works, but on this real dataset, 20 daily candles did not tell the model where the price goes next. That is `models/demo_model.pt`.

![Test result by score group](demo_results/deciles.png)

If the model had skill, these bars would rise from left to right.

## Textbook patterns on real data: does price obey them?

I also tested the named patterns on 418,582 real windows (`python -m candlevision.patterns`). Price rose after 54.5% of all windows. After a **Bullish Engulfing** it rose 53.7% of the time, which is *less* than normal. After **Three Black Crows**, a "sell" pattern, it rose 57.7% of the time. On pure noise, the same test also showed differences of up to 4 points for the rarer patterns, so gaps of this size can be luck.

## Do indicators help?

I trained a second model on 18 indicators (RSI, MACD, Bollinger, moving averages, momentum and others) with the same real data. All numbers are from the test period.

| Model | AUC | 95% range |
|---|---|---|
| Image model | 0.489 | 0.468 to 0.507 |
| Indicator model | 0.493 | 0.471 to 0.512 |
| Both combined | 0.490 | 0.468 to 0.510 |

**No, not on this data.** The reason is simple: indicators are calculated from the same candles, so they contain no new information. On the fake market with a hidden pattern the same code reached 0.592, and on pure noise 0.492, so the code itself works.

## Can you do better?

Maybe a little. The demo used only 5 years of data from one market. With the notebook you get about 20 years and a GPU, so you can train on more data and use an ensemble. Published research gives some hope: Jiang, Kelly and Xiu, *(Re-)Imag(in)ing Price Trends*, Journal of Finance, 2023 (https://ssrn.com/abstract=3756587) trained CNNs on US stock chart images from 1993 to 2000 and reported profitable portfolios on 2001 to 2019. But they:

- used the whole US stock market, not about 100 symbols
- also drew volume and a moving average
- bought and sold large groups of stocks at the same time, so a tiny edge could add up

A tiny edge over thousands of trades is very different from being right about **one** chart.

**What to expect:** balanced accuracy between 49% and 53% on daily data is normal. If you see above 60%, look for a bug first.

## Why nobody can promise high accuracy

- **Competition.** If a simple pattern worked reliably, funds would trade it until it stopped working.
- **Missing information.** Prices react to news, interest rates and earnings. None of these are in the picture.
- **Change.** A pattern that worked in 2010 can fail in 2025.

Be careful with anyone who sells a "90% accurate" chart AI. The usual reasons are a random split, leaked future data, or a test period that was chosen because it looked good.

## Other limits

- **Yahoo's list has survivorship bias.** It contains companies that are big today. Companies that went bankrupt are missing, so history looks better than it was.
- **Trading costs are not included.** Small edges often disappear after fees and spread.
- **BUY does not say how much, or when to exit.** Good trading also needs position size and a stop. This tool has neither.
- **The screenshot reader** was tested on 96 generated charts and on 48 charts in four styles (TradingView, two Binance styles, Charles) from a second drawing library. It found the correct number of candles in all of them, with an error under 4% of the chart height. I had no real app screenshots to test with, so check the orange boxes every time.
- **Only the last 20 candles matter.** The model ignores everything before them.
- This is not financial advice.
