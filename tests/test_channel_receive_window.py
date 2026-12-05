# Copyright (C) 2026 Paramiko contributors
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.

"""
Receive-window enforcement for SSH channel data.

A peer that has completed key exchange and, when the victim is a server,
authentication, can send channel-data and stderr extended-data for an open
channel. Those payloads are stored only while they fit in the receive window
advertised for that channel. The window shrinks as data arrives and grows
only by the amount carried in a window-adjust after the application reads.
A payload that does not fit is not stored, and the transport is disconnected.

These tests fail while incoming data is appended with no remaining-window
check. Each overflowing payload is no larger than the window granted at
open, so a check that looks the original grant up again still fails.

Not covered: extended-data type codes other than stderr (1) are discarded
in ``Channel._feed_extended`` and do not grow either buffer.
``Channel.set_combine_stderr`` only relocates bytes already accepted.
SFTP reads through ``Channel.recv``, so unread SFTP bytes sit in this same
channel buffer.
"""

import threading
import time
from contextlib import contextmanager

import pytest

from paramiko import RSAKey
from paramiko.common import (
    DEFAULT_WINDOW_SIZE,
    MIN_WINDOW_SIZE,
    cMSG_CHANNEL_DATA,
    cMSG_CHANNEL_EXTENDED_DATA,
)
from paramiko.message import Message

from ._util import _support, server, wait_until

# Smallest window Transport.open_channel will actually advertise.
WINDOW = MIN_WINDOW_SIZE
# Below in_window_threshold (WINDOW // 10), so a read grants nothing back.
BELOW_THRESHOLD = 1000
# Above that threshold, so a read grants exactly this many bytes back.
ABOVE_THRESHOLD = 4000


@contextmanager
def opened_session(victim_role, window=WINDOW):
    """
    Yield ``(victim, attacker, channel)``.

    ``victim_role`` is ``"client"`` or ``"server"``. The channel receive
    window on the victim is ``window``. ``attacker`` is the authenticated
    peer; tests inject channel messages through its packetizer so the send
    is not limited by the attacker's own outbound window.
    """
    privkey = RSAKey.from_private_key_file(_support("rsa.key"))
    kwargs = dict(pubkeys=[privkey], connect=dict(pkey=privkey))
    if victim_role == "server":
        kwargs["server_init"] = dict(default_window_size=window)
    with server(**kwargs) as (client, server_transport):
        client_window = window if victim_role == "client" else None
        client_chan = client.open_session(window_size=client_window)
        server_chan = server_transport.accept(2.0)
        assert server_chan is not None
        if victim_role == "client":
            victim = client
            attacker = server_transport
            channel = client_chan
        else:
            victim = server_transport
            attacker = client
            channel = server_chan
        assert channel.transport is victim
        assert channel.in_window_size == window
        yield victim, attacker, channel


def _send(attacker, channel_id, payload, extended=False):
    message = Message()
    if extended:
        message.add_byte(cMSG_CHANNEL_EXTENDED_DATA)
        message.add_int(channel_id)
        message.add_int(1)
    else:
        message.add_byte(cMSG_CHANNEL_DATA)
        message.add_int(channel_id)
    message.add_string(payload)
    attacker.packetizer.send_message(message)


def _stored(channel):
    return len(channel.in_buffer) + len(channel.in_stderr_buffer)


def _wait_stored(channel, size, timeout=5):
    wait_until(lambda: _eq(channel, size), timeout=timeout)


def _eq(channel, size):
    assert _stored(channel) == size


def _assert_window(channel, remaining):
    assert channel.in_window_size == remaining, (
        "receive window is {}, expected {}".format(
            channel.in_window_size, remaining
        )
    )


def _send_quietly(attacker, channel_id, payload, extended=False):
    try:
        _send(attacker, channel_id, payload, extended=extended)
    except (EOFError, OSError):
        # The victim may already have disconnected.
        return


def _assert_rejected(victim, attacker, channel, payload, extended=False):
    """
    ``payload`` exceeds the bytes still remaining in the receive window.

    It must not be appended. The victim transport must disconnect. The
    buffer is measured after the transport goes inactive: closing the pipe
    does not discard bytes that were already fed.
    """
    limit = _stored(channel)
    _send_quietly(attacker, channel.chanid, payload, extended=extended)
    deadline = time.time() + 3
    while time.time() < deadline and victim.is_active():
        time.sleep(0.01)
    stored = _stored(channel)
    assert stored <= limit, (
        "stored {} bytes after a {}-byte payload that exceeded the "
        "remaining window (limit {})".format(stored, len(payload), limit)
    )
    assert not victim.is_active(), (
        "peer that exceeded the receive window is still connected"
    )


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_second_full_window_is_not_stored(victim_role):
    """
    Two payloads, each exactly the window granted at open.

    The first is stored and consumes the window. The second is the same
    size as the original grant, so it still passes a check that looks that
    grant up again, but it does not fit in the bytes still remaining.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        first = b"A" * WINDOW
        _send(attacker, channel.chanid, first)
        _wait_stored(channel, WINDOW)
        _assert_window(channel, 0)
        assert victim.is_active()
        _assert_rejected(victim, attacker, channel, b"B" * WINDOW)


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_extended_data_shares_the_data_window(victim_role):
    """
    Stderr extended-data draws on the same receive window as channel-data.

    The overflowing extended payload is exactly the original window.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        _send(attacker, channel.chanid, b"A" * (WINDOW - 1))
        _send(attacker, channel.chanid, b"B", extended=True)
        _wait_stored(channel, WINDOW)
        assert len(channel.in_buffer) == WINDOW - 1
        assert len(channel.in_stderr_buffer) == 1
        _assert_window(channel, 0)
        assert victim.is_active()
        _assert_rejected(
            victim, attacker, channel, b"C" * WINDOW, extended=True
        )


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_combined_stderr_shares_the_data_window(victim_role):
    """
    With stderr combined into stdout, extended-data still consumes the
    window and lands in the primary buffer via ``Channel._feed``.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        channel.set_combine_stderr(True)
        _send(attacker, channel.chanid, b"A" * WINDOW, extended=True)
        wait_until(
            lambda: _primary_full(channel),
            timeout=5,
        )
        assert len(channel.in_stderr_buffer) == 0
        _assert_window(channel, 0)
        assert victim.is_active()
        _assert_rejected(victim, attacker, channel, b"B", extended=True)


def _primary_full(channel):
    assert len(channel.in_buffer) == WINDOW


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_single_packet_larger_than_window_is_not_stored(victim_role):
    """
    One payload bigger than the granted window is not stored at all,
    including any prefix that would have fit.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        _assert_rejected(victim, attacker, channel, b"Z" * (WINDOW + 1))
        assert _stored(channel) == 0


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_read_below_threshold_does_not_restore_window(victim_role):
    """
    Bytes the application has read but not yet advertised with a
    window-adjust are not available for the peer to send again.

    ``BELOW_THRESHOLD`` is under ``window // 10``, which is the point at
    which ``Channel._check_add_window`` emits an adjust.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        _send(attacker, channel.chanid, b"A" * BELOW_THRESHOLD)
        _wait_stored(channel, BELOW_THRESHOLD)
        _assert_window(channel, WINDOW - BELOW_THRESHOLD)
        got = channel.recv(BELOW_THRESHOLD)
        assert got == b"A" * BELOW_THRESHOLD
        assert _stored(channel) == 0
        _assert_window(channel, WINDOW - BELOW_THRESHOLD)
        assert victim.is_active()

        rest = WINDOW - BELOW_THRESHOLD
        _send(attacker, channel.chanid, b"B" * rest)
        _wait_stored(channel, rest)
        _assert_window(channel, 0)
        assert victim.is_active()
        _assert_rejected(victim, attacker, channel, b"C")


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_window_adjust_restores_only_acked_bytes(victim_role):
    """
    A read large enough to send a window-adjust grants back only the
    bytes just advertised, not the original window.
    """
    with opened_session(victim_role) as (victim, attacker, channel):
        _send(attacker, channel.chanid, b"A" * WINDOW)
        _wait_stored(channel, WINDOW)
        _assert_window(channel, 0)

        got = channel.recv(ABOVE_THRESHOLD)
        assert got == b"A" * ABOVE_THRESHOLD
        assert _stored(channel) == WINDOW - ABOVE_THRESHOLD
        _assert_window(channel, ABOVE_THRESHOLD)
        assert victim.is_active()

        _send(attacker, channel.chanid, b"B" * ABOVE_THRESHOLD)
        _wait_stored(channel, WINDOW)
        _assert_window(channel, 0)
        assert victim.is_active()
        _assert_rejected(victim, attacker, channel, b"C" * ABOVE_THRESHOLD)


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_default_window_shrinks_as_data_arrives(victim_role):
    """
    The default grant is two megabytes. A single in-window payload shrinks
    that grant by the payload length and leaves the session up.
    """
    assert DEFAULT_WINDOW_SIZE == 2 * 1024 * 1024
    privkey = RSAKey.from_private_key_file(_support("rsa.key"))
    with server(pubkeys=[privkey], connect=dict(pkey=privkey)) as (
        client,
        server_transport,
    ):
        client_chan = client.open_session()
        server_chan = server_transport.accept(2.0)
        assert server_chan is not None
        if victim_role == "client":
            victim = client
            attacker = server_transport
            channel = client_chan
        else:
            victim = server_transport
            attacker = client
            channel = server_chan
        assert channel.in_window_size == DEFAULT_WINDOW_SIZE
        payload = b"D" * 32768
        _send(attacker, channel.chanid, payload)
        _wait_stored(channel, len(payload))
        _assert_window(channel, DEFAULT_WINDOW_SIZE - len(payload))
        assert victim.is_active()
        assert channel.recv(len(payload)) == payload


@pytest.mark.parametrize("victim_role", ["client", "server"])
def test_concurrent_packets_cannot_exceed_remaining_window(victim_role):
    """
    Two threads each deliver a payload that fits in the original window.
    Together they exceed the bytes still remaining. Processing both, or
    checking the original grant again for each, stores more than the window.
    """
    half = WINDOW // 2 + 1
    assert half <= WINDOW
    assert half * 2 > WINDOW
    with opened_session(victim_role) as (victim, attacker, channel):
        barrier = threading.Barrier(2)

        def deliver():
            barrier.wait(5)
            _send_quietly(attacker, channel.chanid, b"E" * half)

        threads = [
            threading.Thread(target=deliver),
            threading.Thread(target=deliver),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        deadline = time.time() + 3
        while time.time() < deadline and victim.is_active():
            # Keep observing until the peer is gone or the wait expires.
            if _stored(channel) > WINDOW:
                break
            time.sleep(0.01)
        assert _stored(channel) <= WINDOW, (
            "concurrent payloads stored {}, past the {}-byte window".format(
                _stored(channel), WINDOW
            )
        )
        assert not victim.is_active()
