"""All the settings in one place. Change them here or with command-line flags."""
from dataclasses import dataclass, asdict


@dataclass
class Config:
    # --- what the model sees ---
    window: int = 20          # number of candles in one chart image
    horizon: int = 5          # predict the direction this many candles ahead
    img_height: int = 64      # image height in pixels
    candle_px: int = 4        # pixels per candle: 3 for the body + 1 gap -> width = 20 * 4 = 80

    # --- how the data is split (always by time, never at random) ---
    train_frac: float = 0.70
    val_frac: float = 0.15    # the remaining 15% is the test set
    stride: int = 1           # take every n-th window for training (bigger = faster, less data)

    # --- training ---
    model: str = "cnn"        # "cnn" (small, from scratch) or "resnet18" (transfer learning)
    epochs: int = 15
    batch_size: int = 512
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.5
    patience: int = 3         # stop after this many epochs without a better validation loss
    jitter: float = 0.008     # noise added to prices, copies the error of reading a screenshot
    deadband: float = 0.10    # drop training samples whose move was tiny compared to volatility
    ensemble: int = 1         # train this many models with different seeds and average them
    seed: int = 42

    # --- turning a score into a zone ---
    zone_frac: float = 0.20   # strongest 20% of validation scores = BUY zone, weakest 20% = SELL zone

    def to_dict(self):
        return asdict(self)


# Yahoo Finance symbols. Add or remove what you like.
UNIVERSES = {
    "stocks": """AAPL MSFT AMZN GOOGL NVDA INTC CSCO ORCL IBM TXN QCOM ADBE AMD MU AMAT
        JPM BAC WFC C GS MS AXP USB PNC BLK SCHW MET
        JNJ PFE MRK ABT LLY BMY AMGN GILD MDT UNH CVS TMO DHR
        XOM CVX COP SLB EOG OXY HAL
        PG KO PEP WMT COST TGT MCD SBUX NKE HD LOW DIS CL KMB
        BA CAT GE HON MMM LMT RTX UPS FDX DE UNP CSX NSC EMR
        T VZ CMCSA NEE DUK SO D EXC AEP
        F GM NEM FCX NUE DD APD ECL SHW
        SPY QQQ IWM DIA EFA EEM XLF XLE XLK XLV""".split(),
    "forex": """EURUSD=X GBPUSD=X JPY=X AUDUSD=X NZDUSD=X CAD=X CHF=X EURGBP=X EURJPY=X GBPJPY=X
        AUDJPY=X EURCHF=X EURAUD=X EURCAD=X GBPCHF=X GBPAUD=X""".split(),
    "crypto": """BTC-USD ETH-USD LTC-USD XRP-USD BCH-USD BNB-USD ADA-USD DOGE-USD LINK-USD XLM-USD
        TRX-USD ETC-USD XMR-USD DASH-USD NEO-USD""".split(),
}


def add_args(parser, names):
    """Create a command-line flag for each named Config field."""
    default = Config()
    for name in names:
        value = getattr(default, name)
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)


def from_args(args):
    known = Config().to_dict()
    return Config(**{k: v for k, v in vars(args).items() if k in known})
