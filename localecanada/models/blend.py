"""The blend from flusight-locale-models, for beds and lab positivity: five models that predict growth from the newest week.

own_past: ridge regression on the place's own past. shared_start: starts from weights learned on all places of the same virus.
trees: LightGBM trees plus a small own correction. qtrees: one set of trees per quantile. flat: no change.
Regressions learn each virus on its own; the trees learn from all three viruses together and are told which one it is.
Trained once with `train`, then used for any later week with `forecast`.
"""
import lightgbm as lgb
import numpy as np

from ..clues import week_weights

WEIGHTS = {   # the shares in the blend; each challenge has its own in challenges.toml
    "own_past": 0.12, "shared_start": 0.23, "trees": 0.10, "qtrees": 0.46, "flat": 0.09}
SETTINGS = dict(objective="regression", learning_rate=0.06, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.7,
                bagging_fraction=0.7, bagging_freq=1, lambda_l2=5, seed=1, deterministic=True, force_row_wise=True, num_threads=1, verbose=-1)
ROUNDS, PENALTY, PULL, GROUPS, MIN_WEEKS = 120, 1.0, 300.0, 3, 40


def weighted_quantiles(x, w, levels):
    o = np.argsort(x)
    return np.interp(levels, (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum(), x[o])


def ridge(X, y, w, penalty):
    """The first column (the fixed start) is almost unpenalized."""
    P = np.diag([1e-6] + [penalty] * (X.shape[1] - 1))
    return np.linalg.solve((X * w[:, None]).T @ X + P, (X * w[:, None]).T @ y)


class Blend:
    def __init__(self, levels, weights=WEIGHTS):
        self.levels, self.weights, self.steps = np.asarray(levels, float), weights, {}

    def train(self, histories, steps=(1, 2, 3, 4), extra=None):
        """histories: {virus: History} as known when training. extra: {virus: {place: History}}, places only to learn from."""
        self.viruses = list(histories)
        for step in steps:
            self.steps[step] = self._train_step(histories, step, extra or {})
        return self

    def _train_step(self, histories, step, extra):
        rows = {}
        for k, (virus, h) in enumerate(histories.items()):
            for place, source in [*((p, h) for p in h.main), *extra.get(virus, {}).items()]:
                weeks, beds, X = source.table(place)
                y, X, w = beds[step:] - beds[:-step], X[:-step], week_weights(source, weeks)[:-step]
                season = np.asarray(weeks.year - (weeks.month < 8))[:-step]
                ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
                if ok.sum() < MIN_WEEKS:
                    raise ValueError(f"{virus} {place}: only {ok.sum()} past weeks to learn from")
                rows[virus, place] = X[ok], y[ok], w[ok], season[ok], np.full(ok.sum(), k)
        out, keys = {}, list(rows)
        for virus in histories:   # the regressions and the flat line
            mine = [rows[k] for k in keys if k[0] == virus]
            XX = Xy = 0.0
            for X, y, w, *_ in mine:   # compare each place with itself
                Xc, yc = X - np.average(X, axis=0, weights=w), y - np.average(y, weights=w)
                XX, Xy = XX + (Xc * w[:, None]).T @ Xc, Xy + (Xc * w[:, None]).T @ yc
            shared = np.r_[0.0, np.linalg.solve(XX + PENALTY * np.eye(len(Xy)), Xy)]
            flat = weighted_quantiles(np.concatenate([r[1] for r in mine]), np.concatenate([r[2] for r in mine]), self.levels)
            for key in (k for k in keys if k[0] == virus):
                X, y, w = rows[key][:3]
                Z = np.c_[np.ones(len(y)), X]
                fit = {}
                for name, b in (("own_past", ridge(Z, y, w, PENALTY)), ("shared_start", shared + ridge(Z, y - Z @ shared, w, PULL))):
                    fit[name] = b, weighted_quantiles(y - Z @ b, w, self.levels)
                out[key] = {**fit, "flat": flat}
        F = np.concatenate([np.c_[rows[k][0], rows[k][4]] for k in keys])
        y, w, season = (np.concatenate([rows[k][i] for k in keys]) for i in (1, 2, 3))
        grow = lambda use, **extra: lgb.train({**SETTINGS, **extra}, lgb.Dataset(F[use], y[use], weight=w[use]), ROUNDS)
        everything, unseen = np.ones(len(y), bool), np.zeros(len(y))
        for g in range(GROUPS):   # misses are measured in seasons the trees did not learn from
            held = season % GROUPS == g
            if held.any():
                unseen[held] = grow(~held).predict(F[held]) if (~held).sum() > 300 else np.average(y, weights=w)
        ends = np.cumsum([len(rows[k][1]) for k in keys])[:-1]
        for key, seen in zip(keys, np.split(unseen, ends)):
            X, yk, wk = rows[key][:3]
            Z, miss = np.c_[np.ones(len(yk)), X], yk - seen
            own = ridge(Z, miss, wk, PULL)
            out[key]["trees"] = own, weighted_quantiles(miss - Z @ own, wk, self.levels)
        return out, grow(everything), [grow(everything, objective="quantile", alpha=float(a)) for a in self.levels]

    def forecast(self, virus, h, place, step, parts=False):
        """Quantiles `step` weeks after the newest week of h."""
        fits, trees, quantile_trees = self.steps[step]
        _, beds, X = h.table(place)
        now, last = X[-1:], beds[-1]
        if not (np.isfinite(now).all() and np.isfinite(last)):
            raise ValueError(f"{virus} {place}: missing data in the newest weeks")
        fit, z = fits[virus, place], np.r_[1.0, now[0]]
        F = np.c_[now, self.viruses.index(virus)]
        growth = {name: z @ fit[name][0] + fit[name][1] for name in ("own_past", "shared_start")}
        growth["trees"] = trees.predict(F)[0] + z @ fit["trees"][0] + fit["trees"][1]
        growth["qtrees"] = np.sort([m.predict(F)[0] for m in quantile_trees])
        growth["flat"] = fit["flat"]
        values = {name: np.maximum(np.expm1(last + g), 0) for name, g in growth.items()}
        values["blend"] = sum(self.weights[n] * values[n] for n in self.weights) / sum(self.weights.values())
        return values if parts else values["blend"]
