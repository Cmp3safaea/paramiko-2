# Copyright (C) 2003-2009  Robey Pointer <robeypointer@gmail.com>
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.
#
# Paramiko is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
# A PARTICULAR PURPOSE.  See the GNU Lesser General Public License for more
# details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with Paramiko; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301 USA.

"""
Server check-file must finish, including when a read returns no bytes.

An empty read is end of file. The server hashes only the bytes that exist
in the requested span, advances the file offset by each read's length, and
answers the client. A request that starts at or past the end of the file is
end of file. The same session must still serve a later read.
"""

import os
import threading
from hashlib import md5, sha1

import pytest

_ALGORITHMS = {"md5": md5, "sha1": sha1}
# Long enough that a spinning request cannot be a slow hash of these files.
_TIMEOUT_SECONDS = 2.0


def _expected_check(data, algorithm, start, length, block_size):
    """Hash the bytes a finished check-file call has to cover."""
    if start >= len(data):
        return None
    end = len(data) if length == 0 else min(len(data), start + length)
    if start >= end:
        return None
    window = data[start:end]
    step = len(window) if block_size == 0 else block_size
    digest = _ALGORITHMS[algorithm]
    out = b""
    for offset in range(0, len(window), step):
        out += digest(window[offset : offset + step]).digest()
    return out


def _thread_cpu_seconds(native_id):
    try:
        with open("/proc/self/task/{}/stat".format(native_id), "r") as stat:
            text = stat.read()
    except OSError:
        return 0.0
    fields = text[text.rfind(")") + 2 :].split()
    ticks = os.sysconf("SC_CLK_TCK") or 100
    return (int(fields[11]) + int(fields[12])) / float(ticks)


def _process_cpu_seconds():
    total = 0.0
    for thread in threading.enumerate():
        native_id = getattr(thread, "native_id", None)
        if native_id:
            total += _thread_cpu_seconds(native_id)
    return total


def _finish(fn, timeout=_TIMEOUT_SECONDS):
    box = {}

    def runner():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    before = _process_cpu_seconds()
    worker = threading.Thread(target=runner, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        spun = _process_cpu_seconds() - before
        pytest.fail(
            "check-file did not finish within {:.1f}s "
            "(process CPU advanced {:.2f}s)".format(timeout, spun)
        )
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _put(sftp, name, data):
    path = sftp.FOLDER + "/" + name
    with sftp.open(path, "wb") as remote:
        remote.write(data)
    return path


def _check(sftp, path, algorithm, start, length, block_size):
    with sftp.open(path, "rb") as remote:
        return remote.check(algorithm, start, length, block_size)


@pytest.mark.parametrize("algorithm", ["sha1", "md5"])
@pytest.mark.parametrize("block_size", [0, 256])
def test_check_file_past_eof_hashes_available_bytes(
    sftp, algorithm, block_size
):
    """
    A length past the end of a short file must hash the file and return.

    ``block_size`` 0 is the client default: the server turns it into the
    requested length, which is still past EOF and at least 256.
    """
    data = b"here kitty kitty" * 4
    path = _put(sftp, "short-{}.bin".format(algorithm), data)
    length = len(data) + 4096

    def run():
        with sftp.open(path, "rb") as remote:
            digest = remote.check(algorithm, 0, length, block_size)
            body = remote.read(len(data))
        return digest, body

    digest, body = _finish(run)
    assert body == data
    assert digest == _expected_check(data, algorithm, 0, length, block_size)


def test_check_file_past_eof_includes_short_final_block(sftp):
    """Bytes after the last full block are hashed, then the call returns."""
    data = (b"a" * 256) + (b"b" * 44)
    path = _put(sftp, "tail.bin", data)

    digest = _finish(lambda: _check(sftp, path, "sha1", 0, 10000, 256))

    assert digest == _expected_check(data, "sha1", 0, 10000, 256)
    assert len(digest) == sha1().digest_size * 2


def test_check_file_from_middle_stops_at_eof(sftp):
    """The span hashed is the open file from ``start``, not from byte 0."""
    data = (b"a" * 100) + (b"b" * 50)
    path = _put(sftp, "middle.bin", data)

    digest = _finish(lambda: _check(sftp, path, "sha1", 100, 1000, 256))

    assert digest == _expected_check(data, "sha1", 100, 1000, 256)
    assert digest == sha1(b"b" * 50).digest()


def test_check_file_start_past_eof_is_end_of_file(sftp):
    """A start offset past the end of the file is end of file, not a hang."""
    path = _put(sftp, "past.bin", b"abc")

    with pytest.raises(EOFError):
        _finish(lambda: _check(sftp, path, "sha1", 100, 500, 256))


def test_check_file_empty_file_is_end_of_file(sftp):
    """The first read of an empty file is end of file."""
    path = _put(sftp, "empty.bin", b"")

    with pytest.raises(EOFError):
        _finish(lambda: _check(sftp, path, "md5", 0, 1024, 256))


def test_check_file_large_block_reads_each_byte_once(sftp):
    """
    A block larger than the 64KiB read size must still cover the whole file.

    The requested length is the file size. Each read is at most 64KiB, and
    the offset has to move by that read's length so a later read cannot
    land past the bytes that still belong in the block.
    """
    data = bytes((index * 17) % 256 for index in range(200000))
    path = _put(sftp, "large-block.bin", data)

    digest = _finish(lambda: _check(sftp, path, "sha1", 0, len(data), 0))

    assert digest == sha1(data).digest()


def test_check_file_block_offset_advances_by_bytes_read(sftp):
    """
    Successive blocks start where the previous block stopped.

    Two 70000-byte blocks of a 140000-byte file each take more than one
    read. The digests are the hashes of those two ranges, in order.
    """
    data = bytes((index * 31) % 256 for index in range(140000))
    path = _put(sftp, "blocks.bin", data)
    block_size = 70000

    digest = _finish(
        lambda: _check(sftp, path, "sha1", 0, len(data), block_size)
    )

    assert digest == _expected_check(data, "sha1", 0, len(data), block_size)
    assert len(digest) == sha1().digest_size * 2
