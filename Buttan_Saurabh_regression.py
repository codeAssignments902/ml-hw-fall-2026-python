"""
Sofia ML Regression 2026 Fall (Kaggle)  |  Buttan_Saurabh
=========================================================

Reproducible solution: python Buttan_Saurabh_regression.py --data-dir <folder with the 3 csv files>

What the data showed (exploration summary)
------------------------------------------
* 2500 train rows, 2500 test rows, 20 anonymous numeric features x0..x19.
  About 1% of each feature is missing (NaN), at random. Features are nearly
  uncorrelated with each other (max |corr| = 0.055).
* A plain linear model only reaches R2 ~ 0.27, so the target is nonlinear.
* Feature x17 acts as a "switch": the slopes of the other features flip sign
  between x17 < 0 and x17 > 0, smoothly, like tanh(x17 / 8). The target also
  falls off in a V shape with |x17|.
* Feature x11 plays a similar, weaker role, so the model uses tanh(x11 / 8) * x_i too.
* The residuals plotted against x11 split into two branches: most rows sit near 0,
  but about 13% of rows carry an extra term close to -4 * x11^2. Which rows belong
  to that branch could not be predicted from any feature (classifier AUC ~ 0.5),
  so it is treated as a hidden (latent) group.

Model
-----
1. Feature engineering (60 features):
     x0..x19,  tanh(x17/8) * x_i,  |x17|,  tanh(x11/8) * x_i,  x11^2
2. Mixture of two linear regressions fitted with the EM algorithm:
     y = F(x) . beta + z * d * x11^2 + noise,   z ~ Bernoulli(p), hidden
   EM learns beta, d, p and the noise level. Because z cannot be observed for
   a new row, the prediction is the conditional mean F(x) . beta + p * d * x11^2,
   which is what minimizes squared error (and therefore maximizes R2).
   Compared with plain least squares on the same features, EM stops the
   heavy-tailed rows from distorting the other coefficients (+0.02 R2 in CV).
3. Missing values: each engineered feature is filled with its expected value
   given the observed features (mean of x_i for products, mean of |x17| and
   x11^2 for those terms), not with f(mean), which would be biased for the
   nonlinear terms.

Validation: 5-fold cross-validation repeated 5 times (25 fits), R2 metric.
Libraries: numpy, pandas, scikit-learn only.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import RepeatedKFold

PREFIX = "fall2026_kaggle_linear_regression_challenge_"
FEATURES = [f"x{i}" for i in range(20)]
SWITCH_SCALE = 8.0  # tanh scale for the x17 and x11 switches (CV was flat between 6 and 10)


# --------------------------------------------------------------------------- features
class SwitchFeatures:
    """Builds the 60 engineered features and fills missing values with their expected value."""

    def __init__(self, scale=SWITCH_SCALE):
        self.scale = scale

    def fit(self, X):
        X = np.asarray(X, float)
        self.mean_ = np.nanmean(X, axis=0)
        self.mean_abs_x17_ = np.nanmean(np.abs(X[:, 17]))
        self.mean_x11_sq_ = np.nanmean(X[:, 11] ** 2)
        return self

    def x11_squared(self, X):
        """x11^2 with missing values replaced by E[x11^2] (not E[x11]^2)."""
        v = np.asarray(X, float)[:, 11] ** 2
        return np.where(np.isnan(v), self.mean_x11_sq_, v)

    def transform(self, X):
        X = np.asarray(X, float)
        # Features are independent, so for products E[x_i * g(x_j)] = E[x_i] * g(x_j):
        # mean imputation of the raw values gives the right expectation there.
        Xi = np.where(np.isnan(X), self.mean_, X)
        others17 = [i for i in range(20) if i != 17]
        others11 = [i for i in range(20) if i != 11]
        sw17 = np.tanh(Xi[:, 17] / self.scale)[:, None]
        sw11 = np.tanh(Xi[:, 11] / self.scale)[:, None]
        abs17 = np.where(np.isnan(X[:, 17]), self.mean_abs_x17_, np.abs(X[:, 17]))
        return np.hstack([
            Xi,                      # 20 linear terms
            Xi[:, others17] * sw17,  # 19 terms switched by x17
            abs17[:, None],          # V shape in x17
            Xi[:, others11] * sw11,  # 19 terms switched by x11
            self.x11_squared(X)[:, None],
        ])


# --------------------------------------------------------------------------- model
class LatentGroupRegressor(BaseEstimator, RegressorMixin):
    """Two-component mixture of linear regressions fitted by EM.

    Component 0: y = F.beta + e
    Component 1: y = F.beta + d * x11^2 + e      (probability p, membership hidden)
    predict() returns the conditional mean F.beta + p * d * x11^2.
    """

    def __init__(self, scale=SWITCH_SCALE, max_iter=500, tol=1e-9, p_init=0.1, d_init=-1.0):
        self.scale = scale
        self.max_iter = max_iter
        self.tol = tol
        self.p_init = p_init
        self.d_init = d_init

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.features_ = SwitchFeatures(self.scale).fit(X)
        F = np.c_[np.ones(len(y)), self.features_.transform(X)]
        g = self.features_.x11_squared(X)
        n = len(y)

        beta = np.linalg.lstsq(F, y, rcond=None)[0]
        d, p = self.d_init, self.p_init
        s2 = np.var(y - F @ beta)
        # Stacked design: every row appears once per component, weighted by its responsibility.
        A = np.vstack([np.c_[F, np.zeros(n)], np.c_[F, g]])
        yy = np.r_[y, y]
        prev_ll = -np.inf
        for it in range(self.max_iter):
            # E-step: probability that each row is in the hidden group
            r0 = y - F @ beta
            r1 = r0 - d * g
            l0 = np.log(1 - p) - r0 ** 2 / (2 * s2)
            l1 = np.log(p) - r1 ** 2 / (2 * s2)
            m = np.maximum(l0, l1)
            ll = np.sum(m + np.log(np.exp(l0 - m) + np.exp(l1 - m))) - n / 2 * np.log(2 * np.pi * s2)
            gam = np.exp(l1 - m) / (np.exp(l0 - m) + np.exp(l1 - m))
            # M-step: weighted least squares for (beta, d), then noise variance and p
            w = np.r_[1 - gam, gam]
            Aw = A * w[:, None]
            theta = np.linalg.solve(A.T @ Aw + 1e-8 * np.eye(A.shape[1]), Aw.T @ yy)
            beta, d = theta[:-1], theta[-1]
            s2 = np.sum(w * (yy - A @ theta) ** 2) / n
            p = float(np.clip(gam.mean(), 1e-4, 0.5))
            if abs(ll - prev_ll) < self.tol * abs(ll):
                break
            prev_ll = ll
        self.coef_, self.d_, self.p_, self.sigma_ = beta, d, p, np.sqrt(s2)
        self.n_iter_, self.responsibility_ = it + 1, gam
        return self

    def predict(self, X):
        F = np.c_[np.ones(len(X)), self.features_.transform(X)]
        return F @ self.coef_ + self.p_ * self.d_ * self.features_.x11_squared(X)


class MeanImputedLinear(BaseEstimator, RegressorMixin):
    """Reference: ordinary linear regression on mean-imputed raw features."""

    def fit(self, X, y):
        self.mean_ = np.nanmean(np.asarray(X, float), axis=0)
        self.lr_ = LinearRegression().fit(self._fill(X), y)
        return self

    def _fill(self, X):
        X = np.asarray(X, float)
        return np.where(np.isnan(X), self.mean_, X)

    def predict(self, X):
        return self.lr_.predict(self._fill(X))


# --------------------------------------------------------------------------- main
def cross_validate(model_factory, X, y, n_splits=5, n_repeats=5, seed=7):
    scores = []
    for tr_idx, va_idx in RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(X):
        model = model_factory().fit(X[tr_idx], y[tr_idx])
        scores.append(r2_score(y[va_idx], model.predict(X[va_idx])))
    return np.array(scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--out", default="Buttan_Saurabh.csv")
    ap.add_argument("--skip-cv", action="store_true")
    args = ap.parse_args()

    train = pd.read_csv(os.path.join(args.data_dir, PREFIX + "train.csv"))
    test = pd.read_csv(os.path.join(args.data_dir, PREFIX + "test.csv"))
    sample = pd.read_csv(os.path.join(args.data_dir, PREFIX + "sampleSubmission.csv"))
    X, y = train[FEATURES].to_numpy(float), train["target"].to_numpy(float)
    print(f"train {train.shape}, test {test.shape}, missing cells: train {int(np.isnan(X).sum())}, "
          f"test {int(test[FEATURES].isna().sum().sum())}")

    if not args.skip_cv:
        for name, factory in [("Linear regression (reference)", MeanImputedLinear),
                              ("Switch features + latent-group EM", LatentGroupRegressor)]:
            s = cross_validate(factory, X, y)
            print(f"{name:36s} CV R2 = {s.mean():.4f}  (sd over 25 folds {s.std():.3f})")

    model = LatentGroupRegressor().fit(X, y)
    print(f"EM converged in {model.n_iter_} iterations: hidden group share p = {model.p_:.3f}, "
          f"extra term d = {model.d_:.2f} * x11^2, noise sd = {model.sigma_:.1f}")
    print(f"Train R2 (model.score) = {model.score(X, y):.4f}")

    pred = model.predict(test[FEATURES].to_numpy(float))
    sub = pd.DataFrame({"Id": test["Id"].to_numpy(), "target": pred})
    sub = sample[["Id"]].merge(sub, on="Id", how="left")  # keep the sample file's row order
    assert len(sub) == len(sample) and sub["target"].notna().all()
    sub.to_csv(args.out, index=False)
    print(f"Wrote {args.out}: {len(sub)} rows")


if __name__ == "__main__":
    main()
