"""Preprocessing for the class-weighted logistic-regression baseline (proposal / PS 8 plan).

- numeric features: median imputation (train medians), then standardization
- missing-value indicators: one 0/1 flag per DISTINCT missingness pattern seen in train
  (hundreds of V/id columns go missing together; identical flags add nothing but memory)
- ProductCD, card4, card6: one-hot (as in the proposal)
- the other text columns (emails, M1-M9, device/id strings): frequency encoding
  (share of training rows with that value; unseen/missing -> 0), then standardized
- optional (log_numeric=True): signed log1p on numeric features BEFORE imputation/scaling.
  Counts, amounts and day-deltas here are heavy-tailed and drift over time; on the raw scale a
  linear model is dominated by extreme values and extrapolates the drift (see model.ipynb).
All statistics are learned on the training split only. Output: float32 matrix.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ONEHOT = ("ProductCD", "card4", "card6")


class LRPreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, onehot=ONEHOT, log_numeric=False):
        self.onehot = onehot
        self.log_numeric = log_numeric

    def _num(self, X):
        A = X[self.num_].astype("float32")
        return np.sign(A) * np.log1p(np.abs(A)) if self.log_numeric else A

    def fit(self, X, y=None):
        self.text_ = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.num_ = [c for c in X.columns if c not in self.text_]
        self.oh_ = [c for c in self.onehot if c in self.text_]
        self.freq_cols_ = [c for c in self.text_ if c not in self.oh_]
        self.median_ = self._num(X).median().astype("float32")
        self.levels_ = {c: X[c].dropna().astype(str).value_counts().index.tolist() for c in self.oh_}
        self.freq_ = {c: X[c].astype(str).where(X[c].notna()).value_counts(normalize=True) for c in self.freq_cols_}
        # distinct missingness patterns -> one representative column each
        seen, self.flag_cols_, self.flag_groups_ = {}, [], {}
        for c in X.columns:
            m = X[c].isna().to_numpy()
            if not m.any() or m.all():
                continue
            key = hash(np.packbits(m).tobytes())
            if key not in seen:
                seen[key] = c
                self.flag_cols_.append(c)
                self.flag_groups_[c] = [c]
            else:
                self.flag_groups_[seen[key]].append(c)
        Z = self._raw(X)
        self.mu_ = Z.mean(0)
        self.sd_ = Z.std(0) + 1e-6
        return self

    def _raw(self, X):
        parts = [self._num(X).fillna(self.median_).to_numpy(np.float32)]
        parts.append(np.column_stack([X[c].isna().to_numpy(np.float32) for c in self.flag_cols_]))
        for c in self.oh_:
            v = X[c].astype(str).where(X[c].notna())
            parts.append(np.column_stack([(v == lvl).to_numpy(np.float32) for lvl in self.levels_[c]]))
        if self.freq_cols_:
            parts.append(np.column_stack([
                X[c].astype(str).where(X[c].notna()).map(self.freq_[c]).fillna(0).to_numpy(np.float32)
                for c in self.freq_cols_]))
        return np.hstack(parts)

    def transform(self, X):
        return ((self._raw(X) - self.mu_) / self.sd_).astype(np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.num_ + [f"missing[{c}]" for c in self.flag_cols_]
                        + [f"{c}={lvl}" for c in self.oh_ for lvl in self.levels_[c]]
                        + [f"freq[{c}]" for c in self.freq_cols_])

    def source_feature(self, out_name):
        """Map an output column back to the raw feature it came from (for importance roll-ups)."""
        for pre in ("missing[", "freq["):
            if out_name.startswith(pre):
                return out_name[len(pre):-1]
        return out_name.split("=")[0]
