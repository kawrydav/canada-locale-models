"""Trains what a challenge needs and makes its forecasts.

Flu and RSV: one blend. COVID: the average of two blends. One compares the current level with all past years, the other with the past 52 weeks.
COVID has fallen from year to year, so against all past years it nearly always looks low and the first blend expects a rebound that does not
come. The second goes wrong when COVID climbs above last year's level, as in fall 2026. Error for COVID, average against the first blend alone,
trained once in December 2024 / December 2025: beds 0.92 / 0.97, labs (with Europe, see europe.py) 0.96 / 0.96; January to May 0.87 / 0.92 and 0.94 / 0.91.

A neural network (network.py) has half of the forecast for all three viruses, in both challenges.
"""
from dataclasses import replace

import numpy as np

from . import europe, network, scotland, us_beds
from .models.blend import Blend


class Forecaster:
    def __init__(self, challenge, histories, steps):
        blend = lambda h, extra: Blend(challenge["quantiles"], challenge["mix"]).train(h, steps=steps, extra=extra)
        abroad, admissions = [], []   # places only to learn from, for the beds
        if challenge.get("learn_from_us_beds"):
            abroad, admissions = [us_beds.load()], [network.admissions()]
        if challenge.get("learn_from_scotland"):
            abroad, admissions = [*abroad, scotland.load()], [*admissions, scotland.admissions()]
        extra = {virus: {place: h for places in abroad for place, h in places[virus].items()} for virus in histories} if abroad else {}
        main = blend(histories, extra)
        self.quantiles, self.histories = challenge["quantiles"], histories
        self.share, self.network = challenge.get("network_share", 0), None
        if self.share:
            try:
                kind, lessons = (network.Beds, (abroad, admissions)) if abroad else (network.Labs, (europe.load(),))
                self.network = kind(steps=max(6, *steps)).train(histories, *lessons)
            except Exception as e:   # the blend goes on alone
                print(f"CHECK: the forecast is made without the neural network: {e}")
        self.parts = {virus: [(main, h)] for virus, h in histories.items()}   # the blends to average, each with the history it reads
        if not challenge.get("average_covid_levels"):
            return
        covid = next(virus for virus, h in histories.items() if not h.seasonal)
        places, old = extra.get(covid, {}), main
        if challenge.get("learn_from_europe"):   # for COVID only
            places = {**places, **europe.load()}
            old = blend(histories, {**extra, covid: places})
        recent = replace(histories[covid], recent=True)
        new = blend({**histories, covid: recent}, {**extra, covid: {p: replace(h, recent=True) for p, h in places.items()}})
        self.parts[covid] = [(old, histories[covid]), (new, recent)]

    def forecast(self, virus, place, step):
        blend = np.mean([model.forecast(virus, h, place, step) for model, h in self.parts[virus]], axis=0)
        if self.network is None:
            return blend
        return (1 - self.share) * blend + self.share * self.network.forecast(virus, self.histories[virus], place, step, self.quantiles)
