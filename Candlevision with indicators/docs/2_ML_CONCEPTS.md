# Machine learning ideas in this project

Each idea has a place in the code where you can see it. Read this next to the notebook.

## 1. The task: classification
We show the model a picture and ask one question: will the close be higher 5 candles from now? The answer is yes (1) or no (0), so this is **binary classification**. The model returns a score from 0 to 1.

*See:* `label` in `dataset.py`

## 2. Labels without manual work
You said you have no dataset. You do not need one. Old price data already contains the answer: for a chart from March 2015, we know what happened next. This is how we get hundreds of thousands of labelled examples for free.

*See:* `make_windows` in `dataset.py`

## 3. Train, validation and test
- **Train**: the model learns from this.
- **Validation**: we use it to choose settings and to decide when to stop.
- **Test**: used once at the end, for the honest result.

Most tutorials split the data at random. **With market data that is a serious mistake.** The window from Monday and the window from Tuesday share 19 of 20 candles. If one is in train and the other in test, the model has almost seen the answer. We split by time: old data to train, newest data to test.

*See:* `split_by_time` in `dataset.py`

## 4. Data leakage
Leakage means information from the future gets into training. The result looks great and is useless in real life. It is the most common reason for "95% accurate" trading models. This project defends against it in three ways:
1. The split is by time.
2. Training samples whose answer falls inside the validation period are removed.
3. A test on random fake prices must give about 50%.

## 5. Normalisation
A stock at 5 dollars and one at 500 dollars can have the same shape. Each window is scaled so that its highest price is the top of the image and its lowest price is the bottom. The model learns shapes, not prices.

*See:* `render` in `render.py`

## 6. Convolutional neural network (CNN)
A CNN slides small filters over the image. The first layer finds simple things, such as edges and wicks. Later layers combine them into shapes that cover several candles. Nobody tells it what a "hammer" is. It learns whichever shapes help.

Each block has:
- **Convolution**: the sliding filters
- **Batch normalisation**: keeps the numbers in a good range, so training is stable
- **LeakyReLU**: a non-linear step, needed to learn anything complex
- **Max pooling**: makes the image smaller and keeps the strongest signals

*See:* `CandleCNN` in `model.py`

## 7. Loss, gradient, optimiser
- The **loss** is one number for how wrong the model is. We use binary cross-entropy. Pure guessing gives 0.693.
- The **gradient** says how to change each weight to lower the loss.
- The **optimiser** (AdamW) makes the change. The **learning rate** is the size of the step.
- An **epoch** is one pass over all training data. A **batch** is the group of images used for one step.

*See:* `train_one` in `train.py`

## 8. Overfitting
The model can memorise the training data instead of learning rules. You see it when train loss falls and validation loss rises. Market data is mostly noise, so overfitting is the main enemy here. Our tools against it:
- **Dropout**: switches off random parts of the network during training
- **Weight decay**: keeps weights small
- **Early stopping**: keeps the version with the best validation loss
- **Augmentation**: adds small noise to the candles
- **A small model**: fewer weights can memorise less

## 9. Class balance
Stocks rise on more than half of all days. A lazy model says "up" every time and gets 54%. We give "up" samples a slightly lower weight, and we report **balanced accuracy**, where this trick scores only 50%.

## 10. AUC
Pick one window that went up and one that went down. **AUC** is the chance that the model gives the first one the higher score. 0.5 is guessing and 1.0 is perfect. It is better than accuracy for weak signals, because it uses the whole ranking.

## 11. Baselines
A result means nothing alone. We compare the CNN with logistic regression, a very simple model on the same candles. If the CNN cannot beat it, the CNN adds nothing.

## 12. Ensembles
Train the same model 3 times with different random starts and average the scores. The random errors partly cancel. It is the easiest safe improvement.

## 13. Confidence range
Stocks move together. 500 stocks on one bad day are closer to one test than to 500 tests. We therefore resample whole **weeks** to get an honest 95% range. If the AUC range includes 0.5, you have not shown any skill.

*See:* `bootstrap_range` in `evaluate.py`

## 14. Transfer learning
`--model resnet18` starts from a network trained on photos. It is a famous technique, but candle drawings are very different from photos, so it does not have to win here. Test it yourself.

## 15. Domain gap
Training images are clean drawings, but your screenshots have grids, text and other colours. Models fail when the real input looks different from the training input. We fix that by measuring the candles in the screenshot and redrawing them in the training style.

*See:* `screenshot.py`

## 16. Grad-CAM
A heatmap of where the model looks. It is good for finding bugs. It does not prove that the model has a sensible reason.

*See:* `grad_cam` in `predict.py`
