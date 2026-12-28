# Learn by experiments

Change **one** thing at a time, and write down the **validation** AUC each time. Look at the test set only when you have finished choosing.

## Level 1: understand the tools
1. Run the *planted* and *random* tests. Explain in your own words why both are needed.
2. Set `--dropout 0 --weight-decay 0 --patience 20`. Draw the learning curves. Can you see overfitting?
3. Set `--lr 0.1`, then `--lr 0.00001`. What happens to the loss?
4. Train on 10% of the data with `--stride 10`. How much does the validation AUC change?

## Level 2: improve the model
5. `--ensemble 1` against `--ensemble 5`.
6. `--horizon 1`, `5`, `10`, `20`. Which future is easier to predict?
7. `--window 10`, `20`, `40`. (The screenshot must then show at least that many candles.)
8. `--model resnet18 --lr 2e-4 --batch-size 256`. Is the bigger model better here?
9. Train on stocks and test on forex: download with `--out data/forex.csv.gz`, then run `python -m candlevision.evaluate --data data/forex.csv.gz --no-save`. Does the skill transfer?

## Level 3: change the code
10. Fill the empty blue channel in `render.py` with a moving average line. Use only candles inside the window.
11. In `train.py`, flip a chart upside down and swap its label at the same time. Is this a fair augmentation? When is it not?
12. Predict "will it beat the average stock today?" instead of "will it go up?". This removes the movement of the whole market. Change `ret` in `make_windows`.
13. Add trading costs of 0.1% per trade to the average return in `evaluate.py`. Is anything left?
14. Walk-forward test: train on years 1 to 5 and test on year 6, then train on 1 to 6 and test on 7, and so on.

## What to learn next
- PyTorch official tutorials: https://pytorch.org/tutorials/
- fast.ai course, *Practical Deep Learning for Coders*: https://course.fast.ai/
- Book: *Advances in Financial Machine Learning* by Marcos López de Prado. It explains leakage and testing in finance in depth.

## Rules that keep you honest
- If accuracy is above 60% on daily data, look for a bug before you celebrate.
- The more settings you try, the better the best one looks by pure luck.
- Paper trade (fake money) for some months before you even think about real money.
