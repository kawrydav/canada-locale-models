import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from localecanada import challenges, clues, hub_pr, ontario, weekly

BOTH = challenges.load()
BEDS = BOTH["ontario-beds"]
at = lambda text: datetime.fromisoformat(text).replace(tzinfo=weekly.TORONTO)


@pytest.mark.parametrize("now, opens", [("2026-12-31 23:59", False), ("2027-01-01 00:00", True), ("2027-01-02 23:29", True),
                                        ("2027-01-02 23:30", False), ("2027-01-03 12:00", False), ("2026-11-20 12:00", True),
                                        ("2027-06-04 12:00", False)])
def test_the_hubs_window(now, opens):
    assert (weekly.closed(BEDS, at(now)) is None) == opens


def test_round_and_file_name():
    assert weekly.file_name(BEDS, weekly.current_round(at("2027-01-01 12:00"))) == "2027-01-02-kawrydav-blend.csv"
    assert str(weekly.current_round(at("2027-01-02 23:59"))) == "2027-01-02"


def histories(last):
    out = {}
    for k, virus in enumerate(ontario.NAMES):
        weeks = pd.date_range(end=last, periods=150, freq="7D")
        wave = 200 * np.exp(1.5 * np.cos(2 * np.pi * (np.asarray(weeks.day_of_year) - 10) / 365))
        noise = np.random.default_rng(k)
        beds = pd.DataFrame({p: wave / (1 + i) * np.exp(noise.normal(0, 0.1, 150)) for i, p in enumerate(BEDS["locations"])}, index=weeks)
        out[virus] = clues.History(beds, beds * 0.9, pd.Series(wave / 100, weeks), virus != "covid")
    return out


@pytest.fixture
def job(monkeypatch, tmp_path):
    def go(now, newest, **late):
        weeks = {k: pd.Timestamp(late.get(k, newest)) for k in ("beds", "admissions", "labs")}
        monkeypatch.setattr(ontario, "newest", lambda folder: weeks)
        monkeypatch.setattr(ontario, "load", lambda folder: histories(weeks["beds"]))
        code = weekly.run(BEDS, at(now), folder=tmp_path)
        return code, sorted(p.name for p in (tmp_path / "ontario-beds").glob("*.csv"))
    return go


def test_job_waits_then_saves_once(job, tmp_path):
    assert job("2027-01-08 13:00", "2026-12-26") == (0, [])                       # Friday's data is not out
    assert job("2027-01-08 14:00", "2027-01-02", labs="2026-12-26") == (0, [])    # the lab numbers are still missing
    code, files = job("2027-01-08 18:00", "2027-01-02")
    assert code == 0 and files == ["2027-01-09-kawrydav-blend.csv"]
    before = (tmp_path / "ontario-beds" / files[0]).read_bytes()
    assert job("2027-01-09 12:00", "2027-01-02")[0] == 0 and (tmp_path / "ontario-beds" / files[0]).read_bytes() == before


def test_job_goes_ahead_on_saturday_without_an_update(job, tmp_path):
    assert job("2027-01-02 15:59", "2026-12-12")[1] == []
    assert job("2027-01-02 16:00", "2026-12-12")[1] == ["2027-01-02-kawrydav-blend.csv"]
    t = pd.read_csv(tmp_path / "ontario-beds" / "2027-01-02-kawrydav-blend.csv")
    assert len(t) == 3 * 7 * 4 * 7 and set(t.target_end_date) == {"2027-01-02", "2027-01-09", "2027-01-16", "2027-01-23"}


def test_a_missed_deadline_is_a_failure(job):
    assert job("2027-01-02 23:45", "2026-12-26") == (1, [])


def test_data_that_is_far_too_old_is_refused(job):
    with pytest.raises(ValueError, match="does not fit"):
        job("2027-01-02 17:00", "2026-11-07")


def test_a_unit_without_a_number_keeps_its_previous_one():
    units, weeks = [u for us in ontario.REGIONS.values() for u in us], pd.to_datetime(["2025-08-23", "2025-08-30", "2025-09-06"])
    rows = [dict(zip(("Public health unit", "week", "Outcome", "Number"), (u, w, "Influenza hospital admissions", 10))) for u in units for w in weeks]
    t = pd.DataFrame(rows)
    t.loc[(t["Public health unit"] == "Peel Public Health") & (t.week == weeks[2]), "Number"] = None
    a = ontario.admissions(t, t, "flu")
    assert a.Central.tolist() == [50, 50, 50] and a.Toronto.tolist() == [10, 10, 10]
    with pytest.raises(ValueError, match="change its name"):
        ontario.admissions(t[t["Public health unit"] != "Ontario"], t[t["Public health unit"] != "Ontario"], "flu")


@pytest.mark.parametrize("challenge", BOTH.values(), ids=BOTH)
def test_metadata_fits_the_hubs_form(challenge):
    path, content = hub_pr.metadata(challenge)
    fields = dict(re.findall(r'^(\w+): "?(.*?)"?$', content.decode(), re.M))
    assert path == "model-metadata/kawrydav-blend.yml"
    assert f"{fields['team_abbr']}-{fields['model_abbr']}" == weekly.model_id(challenge)
    assert len(fields["methods"]) <= 200 and fields["license"] == "CC-BY-4.0"
    assert json.loads(re.search(r"model_contributors: (\[.*?\n\])", content.decode(), re.S)[1])[0]["email"] == "kawrydav@gmail.com"


class FakeHub:
    """Just enough of GitHub: files per (repo, branch) and pull requests."""
    def __init__(self):
        self.files, self.prs, self.branches = {}, [], {"main"}

    def call(self, method, path, body=None):
        if path.endswith("/merge-upstream"):
            return 200, {}
        if "/git/ref/heads/" in path:
            return (200, {"object": {"sha": "s"}}) if path.rsplit("/", 1)[1] in self.branches else (404, None)
        if path.endswith("/git/refs"):
            self.branches.add(body["ref"].rsplit("/", 1)[1])
            return 201, {}
        if "/contents/" in path:
            repo, name = path[7:].split("/contents/")
            if method == "PUT":
                self.files[repo, body["branch"], name] = body["content"]
                return 201, {}
            name, ref = name.split("?ref=")
            got = self.files.get((repo, ref, name))
            return (200, {"content": got, "sha": "x"}) if got else (404, None)
        if "/pulls" in path:
            if method == "POST":
                self.prs.append({"state": "open", "html_url": "pr1", "repo": path, **body})
                return 201, self.prs[-1]
            return 200, self.prs
        raise AssertionError(path)


@pytest.mark.parametrize("challenge", BOTH.values(), ids=BOTH)
def test_sends_one_pull_request_with_forecast_and_metadata(challenge, tmp_path, capsys):
    (tmp_path / challenge["name"]).mkdir()
    (tmp_path / challenge["name"] / "2027-01-02-kawrydav-blend.csv").write_text("x")
    gh = FakeHub()
    for now in ("2027-01-02 17:00", "2027-01-02 18:00"):
        assert hub_pr.submit(challenge, gh, at(now), folder=tmp_path) == 0
    assert len(gh.prs) == 1 and gh.prs[0]["repo"] == f"/repos/{challenge['hub']}/pulls"
    assert {k[2] for k in gh.files} == {"model-metadata/kawrydav-blend.yml", "model-output/kawrydav-blend/2027-01-02-kawrydav-blend.csv"}
    assert "unchanged" in capsys.readouterr().out
    hub_pr.submit(challenge, FakeHub(), at("2027-01-02 23:31"), folder=tmp_path)
    assert "Not sending" in capsys.readouterr().out
