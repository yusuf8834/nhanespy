"""Failed and interrupted downloads leave no partial file in the cache."""

from __future__ import annotations

import errno
import io
from collections.abc import Callable
from email.message import Message
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import Mock

import pytest

from nhanespy.cache import cached_doc_path, cached_xpt_path
from nhanespy.cache.atomic import atomic_write
from nhanespy.download import (
    NHANESDownloadError,
    cache_html_document,
    client,
    download_xpt_file,
)

BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/DEMO_J"
BODY = b"0123456789" * 100


class FakeResponse(io.BytesIO):
    """Response that can announce a length and fail after the first chunk."""

    def __init__(
        self,
        payload: bytes,
        *,
        content_length: object = None,
        error: BaseException | None = None,
    ) -> None:
        super().__init__(payload)
        self.error = error
        self.headers = Message()
        if content_length is not None:
            self.headers["Content-Length"] = str(content_length)

    def read(self, size: int | None = -1) -> bytes:
        whole_body = size is None or size < 0
        if self.error is not None and (whole_body or self.tell()):
            raise self.error
        return super().read(size)


def _fetch_xpt(tmp_path: Path, opener: Mock, **kwargs: object) -> Path:
    return download_xpt_file(
        f"{BASE}.XPT", cache_dir=tmp_path, opener=opener, retry_delay=0, **kwargs
    )


def _fetch_html(tmp_path: Path, opener: Mock, **kwargs: object) -> Path:
    return cache_html_document(
        f"{BASE}.htm", cache_dir=tmp_path, opener=opener, retry_delay=0, **kwargs
    ).cache_path


Fetch = Callable[..., Path]
both = pytest.mark.parametrize("fetch", [_fetch_xpt, _fetch_html])


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the test bodies span several chunks."""

    monkeypatch.setattr(client, "_DOWNLOAD_CHUNK_BYTES", 64)


def _files(root: Path) -> list[str]:
    return sorted(path.name for path in root.rglob("*") if path.is_file())


@both
@pytest.mark.parametrize(
    ("error", "raised"),
    [
        (ConnectionResetError("reset"), NHANESDownloadError),
        (IncompleteRead(b"", 10), NHANESDownloadError),
        (KeyboardInterrupt(), KeyboardInterrupt),
    ],
)
def test_interrupted_read_leaves_no_file_and_next_call_downloads(
    fetch: Fetch,
    error: BaseException,
    raised: type[BaseException],
    tmp_path: Path,
) -> None:
    with pytest.raises(raised):
        fetch(tmp_path, Mock(return_value=FakeResponse(BODY, error=error)), retries=0)
    assert _files(tmp_path) == []

    opener = Mock(return_value=FakeResponse(BODY))
    assert fetch(tmp_path, opener).read_bytes() == BODY
    opener.assert_called_once()


@both
@pytest.mark.parametrize("error_type", [OSError, KeyboardInterrupt])
def test_interrupted_write_leaves_no_file_and_next_call_downloads(
    fetch: Fetch,
    error_type: type[BaseException],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_open = Path.open

    def open_full_disk(self: Path, *args: object, **kwargs: object) -> object:
        file = real_open(self, *args, **kwargs)
        proxy = Mock(wraps=file)
        proxy.__enter__ = Mock(return_value=proxy)
        proxy.__exit__ = Mock(side_effect=lambda *exc: file.close())

        def write(data: bytes) -> int:
            file.write(data[:10])
            file.flush()
            assert len(_files(tmp_path)) == 1
            raise error_type(errno.ENOSPC, "No space left on device")

        proxy.write = write
        return proxy

    with monkeypatch.context() as patched:
        patched.setattr(Path, "open", open_full_disk)
        expected = (
            NHANESDownloadError if error_type is OSError else KeyboardInterrupt
        )
        with pytest.raises(expected):
            fetch(tmp_path, Mock(return_value=FakeResponse(BODY)), retries=0)
    assert _files(tmp_path) == []

    assert fetch(tmp_path, Mock(return_value=FakeResponse(BODY))).read_bytes() == BODY


def test_success_leaves_only_the_cache_files(tmp_path: Path) -> None:
    xpt = _fetch_xpt(tmp_path, Mock(return_value=FakeResponse(BODY)))
    html = _fetch_html(tmp_path, Mock(return_value=FakeResponse(BODY)))

    assert xpt == cached_xpt_path(f"{BASE}.XPT", tmp_path)
    assert html == cached_doc_path(f"{BASE}.htm", tmp_path)
    assert _files(tmp_path) == sorted([xpt.name, html.name, f"{html.name}.json"])


@both
def test_short_read_is_retried(fetch: Fetch, tmp_path: Path) -> None:
    opener = Mock(
        side_effect=[
            FakeResponse(BODY[:400], content_length=len(BODY)),
            FakeResponse(BODY, content_length=len(BODY)),
        ]
    )

    assert fetch(tmp_path, opener, retries=1).read_bytes() == BODY
    assert opener.call_count == 2


@both
def test_short_read_fails_after_the_last_attempt(fetch: Fetch, tmp_path: Path) -> None:
    opener = Mock(
        side_effect=lambda *_: FakeResponse(BODY[:400], content_length=len(BODY))
    )

    with pytest.raises(NHANESDownloadError) as caught:
        fetch(tmp_path, opener, retries=1)

    assert "400 of 1000 bytes" in str(caught.value.__cause__)
    assert opener.call_count == 2
    assert _files(tmp_path) == []


@both
def test_invalid_content_length_is_ignored(fetch: Fetch, tmp_path: Path) -> None:
    opener = Mock(return_value=FakeResponse(BODY, content_length="unknown"))

    assert fetch(tmp_path, opener).read_bytes() == BODY


@both
def test_failed_overwrite_keeps_the_previous_copy(fetch: Fetch, tmp_path: Path) -> None:
    cached = fetch(tmp_path, Mock(return_value=FakeResponse(b"previous")))
    files = _files(tmp_path)
    broken = FakeResponse(BODY, error=ConnectionResetError("reset"))

    with pytest.raises(NHANESDownloadError):
        fetch(tmp_path, Mock(return_value=broken), overwrite=True, retries=0)

    assert cached.read_bytes() == b"previous"
    assert _files(tmp_path) == files


def test_concurrent_writers_use_separate_temporary_files(tmp_path: Path) -> None:
    destination = tmp_path / "DEMO_J.XPT"

    with atomic_write(destination) as first:
        first.write(b"first, ")
        with atomic_write(destination) as second:
            second.write(b"second, complete")
        assert destination.read_bytes() == b"second, complete"
        first.write(b"complete")

    assert destination.read_bytes() == b"first, complete"
    assert _files(tmp_path) == ["DEMO_J.XPT"]


def test_truncated_sidecar_from_older_version_is_ignored(tmp_path: Path) -> None:
    page = _fetch_html(tmp_path, Mock(return_value=FakeResponse(BODY)))
    page.with_name(f"{page.name}.json").write_text('{"cache_pa', encoding="utf-8")
    opener = Mock()

    record = cache_html_document(f"{BASE}.htm", cache_dir=tmp_path, opener=opener)

    assert record.from_cache
    assert record.source_url == f"{BASE}.htm"
    assert record.fetched_at is None
    opener.assert_not_called()
