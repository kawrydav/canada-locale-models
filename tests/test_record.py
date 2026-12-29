def test_a_record_of_how_a_forecast_was_made_is_kept(tmp_path, capsys):
    import json
    from localecanada import record
    made, old = tmp_path / "out" / "a" / "new.csv", tmp_path / "out" / "old.csv"
    made.parent.mkdir(parents=True)
    old.write_text("1")
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "in.csv").write_text("x")
    try:
        with record.keep(tmp_path / "out", tmp_path / "records", tmp_path / "data", {"share": 0.5}):
            made.write_text("2")
            print(f"CHECK something in {record.ROOT}")
            raise SystemExit(1)   # the record is kept even then, and the job still ends this way
    except SystemExit as e:
        assert e.code == 1
    assert "CHECK something" in capsys.readouterr().out
    assert [f.relative_to(tmp_path).as_posix() for f in tmp_path.rglob("*.json")] == ["records/a/new.json"]
    kept = json.loads((tmp_path / "records" / "a" / "new.json").read_text(encoding="utf-8"))
    assert kept["settings"] == {"share": 0.5} and kept["printed"] == ["CHECK something in ..."] and set(kept["inputs"]) == {"in.csv"}
    assert kept["forecast_fingerprint"] == record.fingerprint(made) and kept["software"]["numpy"] and kept["code"]["fingerprint"]


def test_trouble_with_the_record_does_not_stop_the_forecast(tmp_path, monkeypatch, capsys):
    from localecanada import record
    monkeypatch.setattr(record, "software", lambda: 1 / 0)
    with record.keep(tmp_path, tmp_path / "records", tmp_path / "none", {}):
        (tmp_path / "new.csv").write_text("2")
    assert (tmp_path / "new.csv").exists() and "CHECK: no record" in capsys.readouterr().out
