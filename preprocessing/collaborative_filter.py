"""
Simple collaborative-filtering baselines.

They exist so the ALS model's numbers can be judged against something:

  GlobalMeanBaseline   predicts the mean training rating for everything
  BiasBaseline         mu + b_u + b_i, regularised biases fitted by alternating
                       closed-form updates (Koren, "Factor in the Neighbors", 2008)

If ALS does not beat BiasBaseline, the latent factors are not adding anything.
"""

import numpy as np


class GlobalMeanBaseline:
    def fit(self, users, items, ratings, n_users, n_items):
        self.mu = float(np.mean(ratings))
        return self

    def predict(self, users, items):
        return np.full(len(users), self.mu)


class BiasBaseline:
    def __init__(self, reg_user: float = 15.0, reg_item: float = 10.0, n_iters: int = 10):
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iters = n_iters

    def fit(self, users, items, ratings, n_users, n_items):
        users = np.asarray(users)
        items = np.asarray(items)
        ratings = np.asarray(ratings, dtype=np.float64)
        self.mu = float(ratings.mean())
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        n_u = np.bincount(users, minlength=n_users)
        n_i = np.bincount(items, minlength=n_items)
        for _ in range(self.n_iters):
            resid = ratings - self.mu - self.bu[users]
            self.bi = np.bincount(items, weights=resid, minlength=n_items) / (self.reg_item + n_i)
            resid = ratings - self.mu - self.bi[items]
            self.bu = np.bincount(users, weights=resid, minlength=n_users) / (self.reg_user + n_u)
        return self

    def predict(self, users, items):
        return self.mu + self.bu[np.asarray(users)] + self.bi[np.asarray(items)]
