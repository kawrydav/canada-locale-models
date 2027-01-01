import pandas as pd

from localecanada import ontario


def beds(last):
    return pd.DataFrame({"Ontario": [100.0, 200.0], "East": [10.0, 20.0]}, index=pd.date_range(end=last, periods=2, freq="7D"))


def test_late_reports_raise_only_ontarios_newest_week():
    out = ontario.late_reports(beds("2026-12-12"), "flu", pd.Timestamp("2026-12-18 17:00"))
    assert out["Ontario"].round(6).tolist() == [100, 202.2] and out["East"].tolist() == [10, 20]


def test_no_late_reports_for_an_old_week_or_for_rsv():
    assert ontario.late_reports(beds("2026-12-12"), "flu", pd.Timestamp("2027-01-02")).equals(beds("2026-12-12"))
    assert ontario.late_reports(beds("2026-12-12"), "rsv", pd.Timestamp("2026-12-18")).equals(beds("2026-12-12"))


def test_the_input_stays_as_it_was():
    b = beds("2026-12-12")
    ontario.late_reports(b, "covid", pd.Timestamp("2026-12-18"))
    assert b.equals(beds("2026-12-12"))
