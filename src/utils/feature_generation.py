import numpy as np
import pandas as pd
import pandas_ta as ta
from scipy import special

class TechnicalIndicators:
    def __init__(self, df):
        self.df = df

    def _add_market_price(self):
        self.df["market_price"] = (self.df["high"] + self.df["low"] + self.df["close"]) / 3
    
    def _add_directional_features(self):
        adx = ta.adx(self.df["high"], self.df["low"], self.df["close"], length=14, scalar=100, mamode="ema")
        dmp = adx["DMP_14"]
        dmn = adx["DMN_14"]

        dmi_dev = dmp - dmn
        self.df["DMI_dev"] = dmi_dev
        self.df["ADX"] = (adx["ADX_14"] / 100).clip(0, 1)
    
    def _add_trend_confirmation_features(self):
        K_length = 10
        D_length = 3
        
        highest_high = self.df["high"].rolling(K_length).max()
        lowest_low = self.df["low"].rolling(K_length).min()
        highlow_range = highest_high - lowest_low
        relative_range = self.df["close"] - (highest_high + lowest_low) / 2

        smooth_relative_range = ta.ema(ta.ema(relative_range, D_length), D_length)
        smooth_highlow_range = ta.ema(ta.ema(highlow_range, D_length), D_length)
        smi = 200 * (smooth_relative_range / (smooth_highlow_range.replace(0, 1e-8)))

        ema_length = 3
        smi_dev = smi - ta.ema(smi, ema_length)
        smi_dev_delta = smi_dev - smi_dev.shift(axis=0, periods=1).fillna(0)
        self.df["SMI_dev_delta"] = smi_dev_delta
        # Session length is 386 bars (09:30-15:55 inclusive), not 390 - the last 4 minutes
        # are dropped at ingest. Using 390 would leave the normalized value < 1 even on a
        # full-day no-reversal run.
        self.df["time_since_reversal"] = (self._time_since_reversal_helper(series=smi, upper_thresh=40, lower_thresh=-40) / 386).clip(0, 1)

    @staticmethod
    def _time_since_reversal_helper(series, upper_thresh, lower_thresh):
        smi= series.to_numpy()
        result = np.zeros_like(smi, dtype=np.float32)
        count = 0
        for i in range(1, len(smi)):
            if (smi[i-1] > upper_thresh and smi[i] < upper_thresh) or (smi[i-1] < lower_thresh and smi[i] > lower_thresh):
                count = 0
            else:
                count += 1
            result[i] = count
        
        return pd.Series(result, index=series.index)
    
    # price z score + information content (used in Shannon Entropy)
    def _add_price_features(self):
        # shift(1) so the current bar's close is not in its own normalization stats —
        # without it the z-score has lookahead leakage (current bar in its own mean/std).
        rolling_mean = self.df["close"].shift(1).rolling(30).mean()
        rolling_std = self.df["close"].shift(1).rolling(30).std(ddof=0)
        self.df["price_zscore"] = ((self.df["close"] - rolling_mean) / rolling_std.replace(0, 1e-8)).clip(-5, 5)

        # standard normal CDF
        calculate_phi = lambda x: 0.5 * (1.0 + special.erf(x / np.sqrt(2.0)))
        phi = 2.0 * (1.0 - calculate_phi(abs(self.df["price_zscore"])))                                                 # two-sided tail prob calculated using
        information = (-np.log(np.maximum(phi, 1e-8)) / 15).clip(-1, 1)                                                 # information content, how "surprising" a price jump is
        self.df["entropy"] = information

    def _add_volatility_zscore(self):
        returns = self.df["close"].pct_change()
        vol = returns.rolling(30).std()
        # shift(1) so the current bar's vol is not in its own normalization stats.
        rolling_mean = vol.shift(1).rolling(30).mean()
        rolling_std = vol.shift(1).rolling(30).std(ddof=0)
        self.df["volatility_zscore"] = ((vol - rolling_mean) / rolling_std.replace(0, 1e-8)).clip(-5, 5)

    # normalize z score columns through tanh
    def _normalize(self):
        cols = ["DMI_dev", "SMI_dev_delta"]
        rolling_mean = self.df[cols].shift(1).rolling(30).mean()
        rolling_std = self.df[cols].shift(1).rolling(30).std(ddof=0)
        self.df[cols] = ((self.df[cols] - rolling_mean) / rolling_std.replace(0, 1e-8)).clip(-5, 5)
        cols.append("price_zscore")
        cols.append("volatility_zscore")
        self.df[cols] = np.tanh(self.df[cols]).clip(-1, 1)
        
    def generate_all_indicators(self):
        self._add_market_price()
        self._add_directional_features()
        self._add_trend_confirmation_features()
        self._add_price_features()
        self._add_volatility_zscore()
        self._normalize()

        return self.df
