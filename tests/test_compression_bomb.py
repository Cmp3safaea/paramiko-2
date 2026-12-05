# Copyright (C) 2026 Paramiko contributors
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.

"""
Tests for the SSH zlib decompression bomb.

These tests fail while the vulnerability is present and pass once it is
fixed. Enabling compression must not advertise the immediate ``zlib``
method, and ``ZlibDecompressor`` must refuse an output larger than
``MAX_DECOMPRESSED_BYTES`` without allocating that output.
"""

import threading
import time
import tracemalloc
import unittest
import zlib
from unittest.mock import Mock

from paramiko import (
    AUTH_SUCCESSFUL,
    IncompatiblePeer,
    Message,
    Packetizer,
    RSAKey,
    SSHClient,
    SSHException,
    ServerInterface,
    Transport,
)
from paramiko.common import (
    DEFAULT_MAX_PACKET_SIZE,
    MSG_IGNORE,
    cMSG_IGNORE,
)
from paramiko.compress import ZlibCompressor, ZlibDecompressor

from ._loop import LoopSocket
from ._util import _support


# RFC 4253 requires implementations to accept an uncompressed payload of
# 32768 bytes. 256 KiB matches the usual SSH packet ceiling (OpenSSH
# PACKET_MAX_SIZE) and is what a fix must not exceed.
MAX_DECOMPRESSED_BYTES = 256 * 1024
# Expansion used to prove the decompressor is unbounded. Far above the
# ceiling, still small enough to run under a test process.
BOMB_BYTES = 2 * 1024 * 1024
# Traced peak allowed while refusing BOMB_BYTES. An allocate-then-check
# fix lands well above this; a max_length cut-off stays under it.
ALLOCATION_CEILING = 1024 * 1024


class _AllowNone(ServerInterface):
    def get_allowed_auths(self, username):
        return "none"

    def check_auth_none(self, username):
        return AUTH_SUCCESSFUL


def _compressed_bomb(factory):
    raw = b"\x00" * BOMB_BYTES
    compressed = factory(raw)
    del raw
    return compressed


def _assert_expansion_refused(testcase, compressed):
    testcase.assertLess(len(compressed), 8192)
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        try:
            ZlibDecompressor()(compressed)
        except (zlib.error, SSHException) as exc:
            raised = exc
        else:
            raised = None
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    testcase.assertIsNotNone(
        raised,
        "decompressor returned a {}-byte expansion of a {}-byte input".format(
            BOMB_BYTES, len(compressed)
        ),
    )
    testcase.assertLess(peak, ALLOCATION_CEILING)


class ZlibDecompressorLimitTests(unittest.TestCase):
    def test_short_payload_round_trips(self):
        raw = b"ssh-packet-body"
        self.assertEqual(raw, ZlibDecompressor()(zlib.compress(raw)))
        self.assertEqual(raw, ZlibDecompressor()(ZlibCompressor()(raw)))

    def test_channel_sized_payload_round_trips(self):
        # Legitimate channel packets are capped at the transport default.
        raw = b"\x00" * DEFAULT_MAX_PACKET_SIZE
        self.assertEqual(raw, ZlibDecompressor()(zlib.compress(raw)))
        self.assertEqual(raw, ZlibDecompressor()(ZlibCompressor()(raw)))

    def test_one_shot_zlib_bomb_is_refused(self):
        _assert_expansion_refused(self, _compressed_bomb(zlib.compress))

    def test_streaming_zlib_bomb_is_refused(self):
        # On-wire format produced by ZlibCompressor (Z_FULL_FLUSH).
        _assert_expansion_refused(
            self, _compressed_bomb(lambda data: ZlibCompressor()(data))
        )

    def test_packetizer_refuses_compressed_bomb(self):
        compressed = _compressed_bomb(zlib.compress)
        reader, writer = self._linked_packetizers()
        reader.set_inbound_compressor(ZlibDecompressor())
        writer.send_message(Message(compressed))
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            try:
                reader.read_message()
            except (zlib.error, SSHException) as exc:
                raised = exc
            else:
                raised = None
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertIsNotNone(raised)
        self.assertLess(peak, ALLOCATION_CEILING)

    def test_packetizer_accepts_short_compressed_payload(self):
        plain = cMSG_IGNORE + b"ping"
        reader, writer = self._linked_packetizers()
        reader.set_inbound_compressor(ZlibDecompressor())
        writer.send_message(Message(zlib.compress(plain)))
        cmd, message = reader.read_message()
        self.assertEqual(MSG_IGNORE, cmd)
        self.assertEqual(b"ping", message.asbytes())

    def _linked_packetizers(self):
        reader_sock = LoopSocket()
        writer_sock = LoopSocket()
        reader_sock.link(writer_sock)
        self.addCleanup(reader_sock.close)
        self.addCleanup(writer_sock.close)
        return Packetizer(reader_sock), Packetizer(writer_sock)


class CompressionNegotiationTests(unittest.TestCase):
    def setUp(self):
        self.socks = LoopSocket()
        self.sockc = LoopSocket()
        self.sockc.link(self.socks)
        self.tc = Transport(self.sockc)
        self.ts = Transport(self.socks)
        self.addCleanup(self.tc.close)
        self.addCleanup(self.ts.close)
        self.addCleanup(self.sockc.close)
        self.addCleanup(self.socks.close)

    def test_use_compression_advertises_only_delayed_zlib(self):
        transport = Transport(sock=Mock())
        transport.use_compression(True)
        self.assertEqual(
            ("zlib@openssh.com", "none"),
            transport.preferred_compression,
        )
        transport._send_message = Mock()
        transport._send_kex_init()
        message = transport._send_message.call_args[0][0]
        message.rewind()
        message.get_byte()
        message.get_bytes(16)
        message.get_list()
        message.get_list()
        message.get_list()
        message.get_list()
        message.get_list()
        message.get_list()
        client_to_server = message.get_list()
        server_to_client = message.get_list()
        self.assertEqual(["zlib@openssh.com", "none"], client_to_server)
        self.assertEqual(["zlib@openssh.com", "none"], server_to_client)
        self.assertNotIn("zlib", client_to_server)
        self.assertNotIn("zlib", server_to_client)

    def test_delayed_zlib_is_not_installed_before_auth(self):
        self._handshake(
            ("zlib@openssh.com",),
            ("zlib@openssh.com",),
        )
        self.assertTrue(self.ts.active)
        self.assertTrue(self.tc.active)
        self.assertEqual("zlib@openssh.com", self.ts.remote_compression)
        self.assertEqual("zlib@openssh.com", self.tc.remote_compression)
        self.assertIsNone(self._inbound(self.ts))
        self.assertIsNone(self._inbound(self.tc))
        self.assertFalse(self.ts.authenticated)
        self.assertFalse(self.tc.authenticated)

    def test_server_enabled_compression_rejects_zlib_only_peer(self):
        self._assert_preauth_zlib_bomb_rejected(victim_is_server=True)

    def test_client_enabled_compression_rejects_zlib_only_peer(self):
        self._assert_preauth_zlib_bomb_rejected(victim_is_server=False)

    def test_explicit_zlib_still_rejects_oversized_server_packet(self):
        self._handshake(("zlib",), ("zlib",))
        self._assert_bomb_drops(victim=self.ts, attacker=self.tc)

    def test_explicit_zlib_still_rejects_oversized_client_packet(self):
        self._handshake(("zlib",), ("zlib",))
        self._assert_bomb_drops(victim=self.tc, attacker=self.ts)

    def test_post_auth_delayed_zlib_rejects_oversized_server_packet(self):
        self._handshake(
            ("zlib@openssh.com",),
            ("zlib@openssh.com",),
            server=_AllowNone(),
        )
        self.tc.auth_none("user")
        self.assertTrue(self.ts.is_authenticated())
        self.assertIsInstance(self._inbound(self.ts), ZlibDecompressor)
        self._assert_bomb_drops(victim=self.ts, attacker=self.tc)

    def test_post_auth_delayed_zlib_rejects_oversized_client_packet(self):
        self._handshake(
            ("zlib@openssh.com",),
            ("zlib@openssh.com",),
            server=_AllowNone(),
        )
        self.tc.auth_none("user")
        self.assertTrue(self.tc.is_authenticated())
        self.assertIsInstance(self._inbound(self.tc), ZlibDecompressor)
        self._assert_bomb_drops(victim=self.tc, attacker=self.ts)

    def test_sshclient_compress_refuses_zlib_only_server(self):
        host_key = RSAKey.from_private_key_file(_support("rsa.key"))
        public = RSAKey(data=host_key.asbytes())
        self.ts.add_server_key(host_key)
        self.ts.get_security_options().compression = ("zlib",)
        event = threading.Event()
        self.ts.start_server(event, ServerInterface())
        client = SSHClient()
        self.addCleanup(client.close)
        client.get_host_keys().add("localhost", public.get_name(), public)
        with self.assertRaises(IncompatiblePeer):
            client.connect(
                "localhost",
                username="user",
                sock=self.sockc,
                compress=True,
                allow_agent=False,
                look_for_keys=False,
                timeout=5,
            )

    def _assert_preauth_zlib_bomb_rejected(self, victim_is_server):
        if victim_is_server:
            victim, attacker = self.ts, self.tc
            self._handshake("enabled", ("zlib",))
        else:
            victim, attacker = self.tc, self.ts
            self._handshake(("zlib",), "enabled")
        self.assertFalse(victim.authenticated)
        self.assertFalse(victim.is_authenticated())
        negotiated = (
            victim.active
            and attacker.active
            and victim.remote_compression == "zlib"
        )
        if not negotiated:
            exc = victim.get_exception() or attacker.get_exception()
            self.assertIsInstance(exc, IncompatiblePeer)
            self.assertIn("compression", str(exc))
            self.assertIsNone(self._inbound(victim))
            return
        self.assertIsInstance(self._inbound(victim), ZlibDecompressor)
        self._assert_bomb_drops(victim=victim, attacker=attacker)

    def _assert_bomb_drops(self, victim, attacker):
        self.assertTrue(victim.initial_kex_done)
        self.assertTrue(victim.active)
        # EXT_INFO (and any other post-NEWKEYS packet) can still be in
        # flight when the handshake event fires. Wait until inbound
        # sequence numbers stop moving, then the next packet is the bomb.
        seq = self._wait_inbound_idle(victim)
        payload = cMSG_IGNORE + (b"\x00" * (MAX_DECOMPRESSED_BYTES + 1))
        attacker._send_message(Message(payload))
        deadline = time.time() + 3
        while time.time() < deadline:
            if not victim.active:
                break
            if victim.packetizer._Packetizer__sequence_number_in != seq:
                time.sleep(0.05)
                break
            time.sleep(0.02)
        self.assertFalse(
            victim.active,
            "compressed packet expanded past {} bytes was accepted".format(
                MAX_DECOMPRESSED_BYTES
            ),
        )
        self.assertIsInstance(
            victim.get_exception(), (zlib.error, SSHException)
        )

    def _wait_inbound_idle(self, transport):
        deadline = time.time() + 2
        last = None
        stable_polls = 0
        while time.time() < deadline:
            seq = transport.packetizer._Packetizer__sequence_number_in
            if seq == last:
                stable_polls += 1
                if stable_polls >= 5:
                    return seq
            else:
                stable_polls = 0
                last = seq
            time.sleep(0.02)
        return transport.packetizer._Packetizer__sequence_number_in

    def _handshake(self, server_compression, client_compression, server=None):
        host_key = RSAKey.from_private_key_file(_support("rsa.key"))
        self.ts.add_server_key(host_key)
        self._set_compression(self.ts, server_compression)
        self._set_compression(self.tc, client_compression)
        server_event = threading.Event()
        client_event = threading.Event()
        self.ts.start_server(server_event, server or ServerInterface())
        self.tc.start_client(client_event)
        self.assertTrue(server_event.wait(5))
        self.assertTrue(client_event.wait(5))

    def _set_compression(self, transport, compression):
        if compression == "enabled":
            transport.use_compression(True)
        else:
            transport.get_security_options().compression = compression

    def _inbound(self, transport):
        return transport.packetizer._Packetizer__compress_engine_in
