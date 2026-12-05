# Copyright (C) 2026 Paramiko contributors
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.

"""
SFTP server reads must not honor an uncapped client length.

A read request carries the length as a 32-bit integer. The packet that
holds it is tiny, so the SSH packet-size limit does not bound the
allocation. The server has to cap the length before the default file
handle calls the underlying file ``read``. These tests are the contract
for that cap: they fail while the client length is forwarded unchanged.
"""

import gc
import os
import shutil
import tempfile
import threading
import tracemalloc
from contextlib import contextmanager

from paramiko import RSAKey, SFTP, SFTPHandle, SFTPServer, Transport
from paramiko.common import DEFAULT_MAX_PACKET_SIZE
from paramiko.sftp import CMD_DATA, CMD_READ, int64

from ._loop import LoopSocket
from ._stub_sftp import StubSFTPServer, StubServer
from ._util import _support

# Ceiling for a single server-side file read. Matches the chunk size
# already used when hashing a file, and is large enough for the 32 KiB
# reads Paramiko's own client sends.
MAX_SFTP_READ = 64 * 1024

# Large enough that an uncapped ``read`` shows up in the traced peak,
# and small enough to run safely. The 32-bit extremes are covered by
# the recording reader, which refuses to allocate them.
ALLOCATION_PROBE = 8 * 1024 * 1024

# Traced-memory ceiling for one capped read, including the SSH reply.
ALLOCATION_LIMIT = 1024 * 1024


class RecordingReader:
    """
    Stand-in that records the size passed to ``read`` and then reads at
    most ``MAX_SFTP_READ`` bytes from the real file.

    Used only for lengths that would exhaust memory if forwarded to the
    real file object. The allocation itself is measured separately, on
    an unwrapped file, with ``ALLOCATION_PROBE``.
    """

    def __init__(self, raw, lengths):
        self.raw = raw
        self.lengths = lengths

    def tell(self):
        return self.raw.tell()

    def seek(self, offset, whence=0):
        return self.raw.seek(offset, whence)

    def read(self, size=-1):
        self.lengths.append(size)
        if size is None or size < 0 or size > MAX_SFTP_READ:
            size = MAX_SFTP_READ
        return self.raw.read(size)

    def fileno(self):
        return self.raw.fileno()

    def close(self):
        self.raw.close()


class RecordingSFTPServer(StubSFTPServer):
    """Stub server whose opened files record the read length."""

    lengths = None

    def open(self, path, flags, attr):
        handle = super().open(path, flags, attr)
        if isinstance(handle, SFTPHandle) and handle.readfile is not None:
            handle.readfile = RecordingReader(
                handle.readfile, RecordingSFTPServer.lengths
            )
        return handle


@contextmanager
def _serve(interface):
    """Authenticated SFTP session against a local stub server."""
    socks = LoopSocket()
    sockc = LoopSocket()
    sockc.link(socks)
    client_transport = Transport(sockc)
    server_transport = Transport(socks)
    server_transport.add_server_key(
        RSAKey.from_private_key_file(_support("rsa.key"))
    )
    ready = threading.Event()
    server_transport.set_subsystem_handler("sftp", SFTPServer, interface)
    # StubServer accepts every password. The value is a placeholder.
    server_transport.start_server(ready, StubServer())
    # Negotiation completes only after the client speaks. connect()
    # drives that handshake and authenticates.
    client_transport.connect(username="user", password="password")
    assert client_transport.is_authenticated()
    client = SFTP.from_transport(client_transport)
    try:
        yield client
    finally:
        client.close()
        client_transport.close()
        server_transport.close()


def _remote_file(payload):
    """
    Write ``payload`` under the stub server's root and return the path
    a client uses to open it, plus the directory to delete.
    """
    directory = tempfile.mkdtemp(prefix="sftp-read-limit-", dir=os.getcwd())
    name = os.path.basename(directory)
    with open(os.path.join(directory, "blob"), "wb") as outfile:
        outfile.write(payload)
    return "/{}/blob".format(name), directory


def _read(client, handle, offset, length):
    kind, msg = client._request(
        CMD_READ, handle, int64(offset), int(length)
    )
    assert kind == CMD_DATA
    return msg.get_string()


def _request_packet_size(handle, offset, length):
    """Size of the SFTP packet that carries this read, before SSH framing."""
    from paramiko.message import Message

    body = Message()
    body.add_int(1)
    body.add_string(handle)
    body.add_int64(offset)
    body.add_int(length)
    # 4-byte length prefix plus the packet type byte.
    return 4 + 1 + len(body.asbytes())


def test_read_at_cap_returns_the_full_chunk():
    """A read of exactly the cap is served in full."""
    payload = b"A" * (MAX_SFTP_READ + 100)
    path, directory = _remote_file(payload)
    try:
        with _serve(StubSFTPServer) as client:
            remote = client.open(path, "rb")
            try:
                data = _read(client, remote.handle, 0, MAX_SFTP_READ)
            finally:
                remote.close()
        assert data == payload[:MAX_SFTP_READ]
    finally:
        shutil.rmtree(directory)


def test_small_read_returns_the_opened_file():
    """An ordinary read returns the file that was opened, unchanged."""
    payload = b"opened-file"
    other = b"other-file"
    path, directory = _remote_file(payload)
    other_path = os.path.join(directory, "other")
    with open(other_path, "wb") as outfile:
        outfile.write(other)
    other_remote = "/" + os.path.basename(directory) + "/other"
    try:
        with _serve(StubSFTPServer) as client:
            decoy = client.open(other_remote, "rb")
            remote = client.open(path, "rb")
            try:
                data = _read(client, remote.handle, 0, len(payload))
            finally:
                remote.close()
                decoy.close()
        assert data == payload
    finally:
        shutil.rmtree(directory)


def test_oversized_read_returns_at_most_the_cap():
    """
    A length above the cap still succeeds, but only the cap is read,
    from the opened file and from the requested offset.
    """
    offset = 100
    payload = bytes(i % 256 for i in range(MAX_SFTP_READ + offset + 4096))
    path, directory = _remote_file(payload)
    try:
        with _serve(StubSFTPServer) as client:
            remote = client.open(path, "rb")
            try:
                data = _read(
                    client, remote.handle, offset, MAX_SFTP_READ + 1024
                )
            finally:
                remote.close()
        assert len(data) == MAX_SFTP_READ
        assert data == payload[offset : offset + len(data)]
    finally:
        shutil.rmtree(directory)


def test_huge_client_length_is_not_forwarded_to_the_file():
    """
    The 32-bit length field is not passed through to the file object.

    The request packet stays far below the SSH max packet size.
    """
    payload = b"bounded-read-target"
    path, directory = _remote_file(payload)
    RecordingSFTPServer.lengths = []
    lengths = (
        2**31 - 1,  # 2147483647, the signed 32-bit maximum
        2**32 - 1,  # the unsigned 32-bit maximum
    )
    try:
        with _serve(RecordingSFTPServer) as client:
            remote = client.open(path, "rb")
            try:
                for length in lengths:
                    packet_size = _request_packet_size(
                        remote.handle, 0, length
                    )
                    assert packet_size < 256
                    assert packet_size < DEFAULT_MAX_PACKET_SIZE
                    data = _read(client, remote.handle, 0, length)
                    assert data == payload
            finally:
                remote.close()
        forwarded = list(RecordingSFTPServer.lengths)
        assert forwarded == [min(n, MAX_SFTP_READ) for n in lengths]
    finally:
        RecordingSFTPServer.lengths = None
        shutil.rmtree(directory)


def test_oversized_read_does_not_allocate_the_client_length():
    """
    A multi-megabyte length on a tiny file must not allocate that many
    bytes. The real buffered file object is used, not a stand-in.
    """
    payload = b"tiny"
    path, directory = _remote_file(payload)
    try:
        with _serve(StubSFTPServer) as client:
            remote = client.open(path, "rb")
            try:
                # Warm the session so the probe measures this read only.
                assert _read(client, remote.handle, 0, len(payload)) == payload
                gc.collect()
                tracemalloc.start()
                tracemalloc.reset_peak()
                try:
                    data = _read(client, remote.handle, 0, ALLOCATION_PROBE)
                    _current, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
            finally:
                remote.close()
        assert data == payload
        assert peak < ALLOCATION_LIMIT, peak
    finally:
        shutil.rmtree(directory)
