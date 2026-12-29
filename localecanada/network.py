"""Small neural networks, mixed with the blend in training.py: one for the Ontario beds and one for Canada's lab positivity.

Each is one network for flu, COVID and RSV. It sees the blend's clues plus the last seven weeks of the place and of the whole province or country (for
beds also of admissions), and predicts all quantiles of the growth for all weeks ahead at once, trained on the interval score of the log numbers.
First it learns from our places and places abroad together, then from ours alone. The average of several networks that differ only in their random start.
Beds: abroad are hospital beds and admissions in the US states (us_beds.py) and Scotland (scotland.py). Labs: US health regions and, for COVID, Europe (europe.py).

us-admissions.csv: weekly admissions by state for the three viruses, from the CDC (NHSN, as in the target data of its flu, COVID-19 and RSV forecast
hubs), public domain. A fixed copy up to December 12, 2026: only past weeks are learned from. RSV from November 9, 2024, when reporting became mandatory.

Needs PyTorch. Without it, `Unavailable` is raised and the blend goes on alone.
"""
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import labs
from .challenges import ROOT
from .clues import NAMES, PROVINCE, table, week_weights

LEVELS = np.array([0.01, 0.025, *np.arange(0.05, 0.951, 0.05), 0.975, 0.99]).round(3)
BACK, LIMIT = 7, 5.0
LEVEL_CLUES = [NAMES.index(n) for n in ("beds level", "lab level", "lab vs beds")]
MIN_WEEKS = 20   # places with fewer weeks of admissions are left out
WHOLE = ("US", "Scotland")   # the columns with a whole country


class Unavailable(ValueError):
    """The network cannot be used now."""


def lags(a):
    """The log level 1 to 7 weeks earlier, minus now."""
    return np.stack([np.r_[np.full(k, np.nan), a[:-k]] - a for k in range(1, BACK + 1)], axis=1)


def recent(weeks, own, other, whole, seasonal):
    """What every series has, one row per week: 7 own lags, own value, 7 lags of the other measure, 7 of the whole province or country,
    level against all weeks and the past 52, whether the other measure is known, season."""
    s, lag, year = pd.Series(own), lags(other), np.asarray(weeks.day_of_year) * 2 * np.pi / 365.25
    season = [f(k * year) * seasonal for k in (1, 2) for f in (np.sin, np.cos)]
    return np.c_[lags(own), own, lag, lags(whole), s - s.mean(), s - s.rolling(52, min_periods=26).mean(), np.isfinite(lag).all(axis=1), np.stack(season, axis=1)]


def place_rows(h, place):
    """(weeks, clues, recent weeks) of one place with beds."""
    weeks, beds, X = table(replace(h, recent=False), place)
    levels = table(replace(h, recent=True), place)[2][:, LEVEL_CLUES]
    log = lambda s: np.log1p(s.reindex(weeks)).to_numpy(float)
    return weeks, np.c_[X, levels], recent(weeks, beds, log(h.admissions[place]), log(h.beds[PROVINCE]), h.seasonal)


def growth(a, steps):
    return np.stack([np.r_[a[k:], np.full(k, np.nan)] - a for k in range(1, steps + 1)], axis=1)


def admissions(path=ROOT / "us-admissions.csv"):
    """{virus: weeks x states}, with the whole country as US."""
    t = pd.read_csv(path, parse_dates=["week"], dtype={"location": str})
    return {v: g.pivot(index="week", columns="location", values="admissions").asfreq("7D") for v, g in t.groupby("virus")}


def usable(X, y, w, virus, needed, limit=np.inf):
    """The rows with all needed inputs and something to predict; growth beyond the limit is cut."""
    ok = np.isfinite(X[:, needed]).all(axis=1) & np.isfinite(y).any(axis=1)
    return X[ok], np.clip(y[ok], -limit, limit), w[ok], np.full(ok.sum(), virus)


def join(parts):
    return [np.concatenate(p) for p in zip(*parts)]


@dataclass
class Network:
    """What both networks share. Below: Beds and Labs, which say what the network sees and learns from."""
    steps: int = 6             # weeks ahead
    seeds: int = 8             # networks averaged
    width: int = 64
    dropout: float = 0.15
    blur: float = 0.2          # random noise added to the inputs in training, so that it does not memorize them
    decay: float = 0.01
    rate: float = 0.004
    batch: int = 512
    passes_all: int = 14       # over Ontario and the places abroad
    passes_own: int = 6        # then over Ontario only, at a quarter of the learning rate
    others_per_row: int = 8
    maximum: float = np.inf

    def train(self, histories, *more):
        """histories: {virus: history} of the places we forecast. more: the other places to learn from, see lessons."""
        try:
            import torch
        except ImportError as e:
            raise Unavailable("PyTorch is not installed") from e
        torch.set_num_threads(1)
        self.torch, self.viruses = torch, list(histories)
        own, parts = self.lessons(histories, *more)
        X, y, w, virus = join(own)
        tensor = self.tensor
        self.middle, self.spread = np.nan_to_num(np.nanmean(X, axis=0)), np.nan_to_num(np.nanstd(X, axis=0)) + 1e-6
        mine = self.inputs(X, virus, 2), tensor(y), tensor(w / w.mean())
        parts = [join(p) for p in parts]
        others = torch.cat([self.inputs(p[0], p[3], i) for i, p in enumerate(parts)]), tensor(np.concatenate([p[1] for p in parts]))
        group, chance = np.concatenate([p[3] + 3 * i for i, p in enumerate(parts)]), np.concatenate([p[2] for p in parts])
        chance = chance / np.bincount(group, chance)[group]   # each virus and source equally often
        self.size = tensor(np.nanstd(y, axis=0))
        self.nets = [self.train_one(seed, mine, others, chance / chance.sum()) for seed in range(self.seeds)]
        return self

    def tensor(self, x):
        return self.torch.tensor(np.asarray(x), dtype=self.torch.float32)

    def inputs(self, X, virus, source):
        """Scaled inputs (0 where unknown) and tags for the virus and where a row is from."""
        scaled = np.clip(np.nan_to_num((X - self.middle) / self.spread), -LIMIT, LIMIT)
        return self.tensor(np.c_[scaled, np.eye(3)[virus], np.eye(3)[np.full(len(X), source)]])

    def train_one(self, seed, own, others, chance):
        torch, nn = self.torch, self.torch.nn
        levels = self.tensor(LEVELS)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = nn.Sequential(nn.Linear(own[0].shape[1], self.width), nn.SiLU(), nn.Dropout(self.dropout), nn.Linear(self.width, self.width), nn.SiLU(),
                            nn.Dropout(self.dropout), nn.Linear(self.width, self.steps * len(LEVELS)))
        nn.init.zeros_(net[-1].weight)
        with torch.no_grad():   # start from a plain bell curve around "no change"
            net[-1].bias.copy_((self.tensor([NormalDist().inv_cdf(float(q)) for q in LEVELS]) * 0.8).repeat(self.steps))
        for passes, rate, extra in ((self.passes_all, self.rate, self.others_per_row * len(own[0])), (self.passes_own, self.rate / 4, 0)):
            optimizer = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=self.decay)
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, total_steps=passes * -(-(len(own[0]) + extra) // self.batch))
            for _ in range(passes):
                X, y, w = own
                if extra:
                    i = torch.tensor(rng.choice(len(chance), extra, p=chance))
                    X, y, w = torch.cat([X, others[0][i]]), torch.cat([y, others[1][i]]), torch.cat([w, torch.ones(extra)])
                for i in torch.randperm(len(X)).split(self.batch):
                    known = torch.isfinite(y[i])
                    out = net(X[i] + self.blur * torch.randn_like(X[i])).view(-1, self.steps, len(LEVELS)) * self.size[None, :, None]
                    miss = torch.nan_to_num(y[i])[..., None] - out
                    loss = (torch.maximum(levels * miss, (levels - 1) * miss).mean(-1) * known * w[i][:, None]).sum() / known.sum()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    schedule.step()
        return net.eval()

    def forecast(self, virus, h, place, step, quantiles):
        """Quantiles `step` weeks after the newest week of h."""
        X, level = self.see(h, place)
        x = self.inputs(X[-1:], [self.viruses.index(virus)], 2)
        with self.torch.no_grad():
            g = np.mean([n(x).view(self.steps, -1)[step - 1].numpy() for n in self.nets], axis=0) * float(self.size[step - 1])
        values = np.clip(np.expm1(np.sort(g) + level[-1]), 0, self.maximum)
        return values[[int(np.argmin(abs(LEVELS - q))) for q in quantiles]]


class Beds(Network):
    """Ontario beds; also learns from beds and admissions in the US states and Scotland."""

    def see(self, h, place):
        _, clues, X = place_rows(h, place)
        return np.c_[clues, X], X[:, BACK]

    def lessons(self, histories, abroad, admissions):
        """abroad: [{virus: {place: History}}] of beds, one per country. admissions: [{virus: table}], with the whole country as one of the columns."""
        n = len(NAMES) + len(LEVEL_CLUES)
        full = n + np.r_[0:8, 15:22]   # own and national recent weeks

        def rows(k, weeks, clues, X, source, *limits):
            return usable(np.c_[clues, X], growth(X[:, BACK], self.steps), week_weights(source, weeks), k, *limits)

        viruses = list(enumerate(histories.items()))
        own = [rows(k, *place_rows(h, place), h, n + np.r_[0, 7, 15]) for k, (_, h) in viruses for place in h.main]
        beds = [rows(k, *place_rows(h, place), h, full, 3) for places in abroad for k, (virus, _) in viruses for place, h in places[virus].items()]
        adm = []
        for tables in admissions:
            for k, (virus, h) in viruses:
                t = tables[virus]
                whole = next(c for c in WHOLE if c in t)
                country = np.log1p(t[whole]).to_numpy(float)
                for place in t.columns.drop(whole):
                    if t[place].notna().sum() >= MIN_WEEKS:
                        X = recent(t.index, np.log1p(t[place]).to_numpy(float), np.full(len(t), np.nan), country, h.seasonal)
                        adm.append(rows(k, t.index, np.full((len(t), n), np.nan), X, h, full, 3))
        return own, [beds, adm]


@dataclass
class Labs(Network):
    """Canada's lab positivity; also learns from the US health regions and, for COVID, from Europe."""
    others_per_row: int = 2
    maximum: float = 100

    def see(self, h, place):
        """The trees' clues, the level against the past 52 weeks, 7 lags, the value, 7 lags of the whole country."""
        _, s, clues = h.table(place)
        nation = np.log1p(h.main[labs.NATION if place in labs.PLACES else h.abroad]).to_numpy(float)
        return np.c_[clues, replace(h, recent=True).table(place)[2][:, labs.NAMES.index("level")], lags(s), s, lags(nation)], s

    def lessons(self, histories, europe):
        """histories also hold the US regions. europe: {country: LabHistory} for COVID."""
        own, others = [], []
        for k, h in enumerate(histories.values()):
            places = [(h, place) for place in h.main] + ([] if h.seasonal else [(e, country) for country, e in europe.items()])
            for source, place in places:
                X, s = self.see(source, place)
                n, home = len(labs.NAMES), place in labs.PLACES
                rows = usable(X, growth(s, self.steps), week_weights(source, source.main.index), k, np.r_[0:n + 2, n + 1 + BACK, n + 2 + BACK], 9 if home else 3)
                (own if home else others).append(rows)
        return own, [others]
