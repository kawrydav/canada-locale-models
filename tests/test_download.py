import io
import urllib.error

import pytest

from localecanada import download


def replies(monkeypatch, *answers):
    download.fetch.cache_clear()
    left, waited = list(answers), []

    def urlopen(url, timeout):
        a = left.pop(0)
        if isinstance(a, Exception):
            raise a
        return io.BytesIO(a)
    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(download.time, "sleep", waited.append)
    return left, waited


def http(code):
    return urllib.error.HTTPError("x", code, "trouble", {}, None)


def test_tries_again_after_short_trouble(monkeypatch):
    left, waited = replies(monkeypatch, http(503), TimeoutError(), b"numbers")
    assert download.fetch("x") == b"numbers" and waited == [5, 20] and not left


def test_downloads_the_same_file_once(monkeypatch):
    replies(monkeypatch, b"numbers")
    assert download.fetch("x") == download.fetch("x") == b"numbers"


def test_gives_up_in_the_end(monkeypatch):
    left, waited = replies(monkeypatch, *[http(429)] * 4)
    with pytest.raises(urllib.error.HTTPError):
        download.fetch("x")
    assert waited == [5, 20, 60] and not left


def test_a_missing_file_fails_at_once(monkeypatch):
    left, waited = replies(monkeypatch, http(404), b"never")
    with pytest.raises(urllib.error.HTTPError):
        download.fetch("x")
    assert waited == [] and len(left) == 1
