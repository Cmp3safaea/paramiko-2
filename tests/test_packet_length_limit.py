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
SSH packet length must be capped before the body is read.

``Packetizer.read_message`` takes the 4-byte packet length from the peer and
passes it to ``read_all``. These tests require that length to be rejected
with ``SSHException`` when it is greater than ``MAX_PACKET_LENGTH`` (256 KiB),
before the remainder of the packet is read. ``socket.recv`` allocates a
buffer of the requested size, so an uncapped length is held in memory even
when the peer has not sent the body.

The ceiling applies to every inbound framing mode:

* cleartext, used for the banner and key exchange, before authentication
* encrypt-and-MAC (the default ``aes128-ctr`` + ``hmac-sha2-256`` path)
* encrypt-then-MAC (length is not encrypted and is checked before the MAC)
* AES-GCM (length is associated data and is checked before ``decrypt``)

A packet at or below the ceiling, including one larger than the default
channel packet size (32 KiB), must still be delivered.
"""

import socket
import struct
import threading
import time
import tracemalloc
import unittest
from hashlib import sha256

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from paramiko import Message, Packetizer, RSAKey, ServerInterface, Transport
from paramiko.common import byte_chr
from paramiko.ssh_exception import SSHException


# Peer packet_length values above this must be rejected before read_all of
# the body. 256 KiB matches the usual SSH implementation ceiling.
MAX_PACKET_LENGTH = 256 * 1024

# Large enough that a missing check shows up in tracemalloc, small enough
# that a vulnerable run can allocate it once without exhausting the machine.
HUGE_PACKET_LENGTH = (32 * 1024 * 1024) + 12


class RecordingSocket:
    """Real socket that records the size requested from each ``recv``."""

    def __init__(self, sock):
        self._sock = sock
        self.recv_sizes = []
        self._closed = False

    def recv(self, n):
        self.recv_sizes.append(n)
        return self._sock.recv(n)

    def send(self, data):
        return self._sock.send(data)

    def close(self):
        self._closed = True
        return self._sock.close()

    def settimeout(self, timeout):
        return self._sock.settimeout(timeout)

    def getpeername(self):
        try:
            return self._sock.getpeername()
        except Exception:
            return ("unknown", 0)

    def __getattr__(self, name):
        return getattr(self._sock, name)


def _read_line(sock):
    sock.settimeout(2)
    buf = b""
    while b"\n" not in buf:
        chunk = sock.recv(256)
        if not chunk:
            break
        buf += chunk
    return buf


def _drain(sock):
    sock.settimeout(0.2)
    try:
        while sock.recv(65536):
            pass
    except Exception:
        return


class PacketLengthLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host_key = RSAKey.generate(2048)

    def tearDown(self):
        if tracemalloc.is_tracing():
            tracemalloc.stop()

    def _assert_packetizer_rejects(self, setup, wire_bytes):
        raw_read, raw_write = socket.socketpair()
        recorder = RecordingSocket(raw_read)
        recorder.settimeout(0.2)
        packetizer = Packetizer(recorder)
        setup(packetizer)
        raw_write.sendall(wire_bytes)
        box = {}

        def _read():
            try:
                box["ret"] = packetizer.read_message()
            except Exception as exc:
                box["exc"] = exc

        # 128 KiB is below the buffer socket.recv allocates for a length
        # just over the ceiling, and above anything read_message needs in
        # order to see that length and reject it.
        memory_limit = 128 * 1024
        tracemalloc.start()
        worker = threading.Thread(target=_read)
        worker.start()
        deadline = time.time() + 2
        try:
            while time.time() < deadline and worker.is_alive():
                if sum(recorder.recv_sizes) > MAX_PACKET_LENGTH:
                    break
                time.sleep(0.02)
            if worker.is_alive():
                packetizer.close()
                worker.join(2)
            _current, peak = tracemalloc.get_traced_memory()
            self.assertFalse(
                worker.is_alive(), "read_message did not return"
            )
            self._assert_not_buffered(
                recorder.recv_sizes, peak, memory_limit
            )
            self.assertNotIn(
                "ret", box, "oversized packet was accepted"
            )
            self.assertIsInstance(box.get("exc"), SSHException)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            packetizer.close()
            raw_write.close()
            worker.join(2)

    def _assert_not_buffered(self, sizes, peak, memory_limit):
        buffered = sum(sizes) > MAX_PACKET_LENGTH or peak >= memory_limit
        self.assertFalse(
            buffered,
            "oversized length was buffered: recv {} ({} bytes), "
            "peak {:.1f} KiB".format(sizes, sum(sizes), peak / 1024),
        )

    def _wait_for_reject(self, transport, recorder, mark, memory_limit):
        deadline = time.time() + 3
        while time.time() < deadline:
            attacked = recorder.recv_sizes[mark:]
            if sum(attacked) > MAX_PACKET_LENGTH:
                break
            if not transport.is_active():
                break
            time.sleep(0.02)
        exc = transport.get_exception()
        attacked = list(recorder.recv_sizes[mark:])
        _current, peak = tracemalloc.get_traced_memory()
        self._assert_not_buffered(attacked, peak, memory_limit)
        self.assertIsInstance(exc, SSHException)
        self.assertFalse(transport.is_active())

    def test_cleartext_length_above_ceiling_is_rejected(self):
        # block size 8: (packet_size - 4) must be divisible by 8, and the
        # follow-up read must be strictly larger than the ceiling.
        packet_size = MAX_PACKET_LENGTH + 4 + 8
        header = struct.pack(">I", packet_size) + b"\x00" * 4
        self._assert_packetizer_rejects(lambda p: None, header)

    def test_etm_length_above_ceiling_is_rejected(self):
        packet_size = MAX_PACKET_LENGTH + 64
        header = struct.pack(">I", packet_size) + b"\x00" * 12

        def setup(packetizer):
            key = b"\x11" * 16
            iv = b"\x22" * 16
            decryptor = Cipher(
                algorithms.AES(key), modes.CTR(iv)
            ).decryptor()
            packetizer.set_inbound_cipher(
                decryptor, 16, sha256, 32, b"\x33" * 32, etm=True
            )

        self._assert_packetizer_rejects(setup, header)

    def test_gcm_length_above_ceiling_is_rejected(self):
        packet_size = MAX_PACKET_LENGTH + 64
        header = struct.pack(">I", packet_size) + b"\x00" * 12

        def setup(packetizer):
            packetizer.set_inbound_cipher(
                AESGCM(b"\x44" * 16),
                16,
                None,
                16,
                None,
                aead=True,
                iv_in=b"\x55" * 12,
            )

        self._assert_packetizer_rejects(setup, header)

    def test_encrypt_and_mac_length_above_ceiling_is_rejected(self):
        # Default post-kex framing: length sits inside the first ciphertext
        # block and is used only after that block is decrypted, still before
        # the MAC is checked.
        packet_size = MAX_PACKET_LENGTH + 12
        key = b"\x66" * 16
        iv = b"\x77" * 16
        plain = struct.pack(">I", packet_size) + b"\x00" * 12
        wire = Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor().update(
            plain
        )

        def setup(packetizer):
            decryptor = Cipher(
                algorithms.AES(key), modes.CTR(iv)
            ).decryptor()
            packetizer.set_inbound_cipher(
                decryptor, 16, sha256, 32, b"\x88" * 32, etm=False
            )

        self._assert_packetizer_rejects(setup, wire)

    def test_cleartext_packet_larger_than_channel_default_is_accepted(self):
        # Ceiling is 256 KiB, not the 32 KiB channel default.
        raw_read, raw_write = socket.socketpair()
        try:
            reader = Packetizer(raw_read)
            writer = Packetizer(raw_write)
            payload = b"A" * 200000
            message = Message()
            message.add_byte(byte_chr(94))
            message.add_string(payload)
            writer.send_message(message)
            cmd, parsed = reader.read_message()
            self.assertEqual(94, cmd)
            self.assertEqual(payload, parsed.get_string())
        finally:
            raw_read.close()
            raw_write.close()

    def test_etm_gcm_and_ctr_packets_under_ceiling_are_accepted(self):
        cases = ("etm", "gcm", "ctr")
        for mode in cases:
            with self.subTest(mode=mode):
                self._assert_roundtrip(mode)

    def _assert_roundtrip(self, mode):
        raw_read, raw_write = socket.socketpair()
        try:
            reader = Packetizer(raw_read)
            writer = Packetizer(raw_write)
            payload = b"ok-" + mode.encode("ascii")
            if mode == "etm":
                key = b"\x11" * 16
                iv = b"\x22" * 16
                reader.set_inbound_cipher(
                    Cipher(algorithms.AES(key), modes.CTR(iv)).decryptor(),
                    16,
                    sha256,
                    32,
                    b"\x33" * 32,
                    etm=True,
                )
                writer.set_outbound_cipher(
                    Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor(),
                    16,
                    sha256,
                    32,
                    b"\x33" * 32,
                    etm=True,
                )
            elif mode == "gcm":
                key = b"\x44" * 16
                iv = b"\x55" * 4 + b"\x00" * 8
                reader.set_inbound_cipher(
                    AESGCM(key),
                    16,
                    None,
                    16,
                    None,
                    aead=True,
                    iv_in=iv,
                )
                writer.set_outbound_cipher(
                    AESGCM(key),
                    16,
                    None,
                    16,
                    None,
                    aead=True,
                    iv_out=bytes(iv),
                )
            else:
                key = b"\x66" * 16
                iv = b"\x77" * 16
                reader.set_inbound_cipher(
                    Cipher(algorithms.AES(key), modes.CTR(iv)).decryptor(),
                    16,
                    sha256,
                    32,
                    b"\x88" * 32,
                    etm=False,
                )
                writer.set_outbound_cipher(
                    Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor(),
                    16,
                    sha256,
                    32,
                    b"\x88" * 32,
                    etm=False,
                )
            message = Message()
            message.add_byte(byte_chr(2))
            message.add_string(payload)
            writer.send_message(message)
            cmd, parsed = reader.read_message()
            self.assertEqual(2, cmd)
            self.assertEqual(payload, parsed.get_string())
        finally:
            raw_read.close()
            raw_write.close()

    def test_server_rejects_oversized_length_during_handshake(self):
        # Just over the ceiling, on the unauthenticated cleartext path.
        packet_size = MAX_PACKET_LENGTH + 4 + 8
        self._exercise_server_handshake(packet_size, memory_limit=192 * 1024)

    def test_server_does_not_allocate_huge_cleartext_length(self):
        # 32 MiB length field. recv allocates that much before any body byte.
        self._exercise_server_handshake(
            HUGE_PACKET_LENGTH, memory_limit=2 * 1024 * 1024
        )

    def _exercise_server_handshake(self, packet_size, memory_limit):
        raw_s, raw_c = socket.socketpair()
        recorder = RecordingSocket(raw_s)
        server = Transport(recorder)
        try:
            server.start_server(event=threading.Event())
            banner = _read_line(raw_c)
            self.assertTrue(banner.startswith(b"SSH-2.0-"), banner)
            mark = len(recorder.recv_sizes)
            tracemalloc.start()
            raw_c.sendall(
                b"SSH-2.0-attacker\r\n"
                + struct.pack(">I", packet_size)
                + b"\x00" * 4
            )
            drainer = threading.Thread(target=_drain, args=(raw_c,))
            drainer.daemon = True
            drainer.start()
            self._wait_for_reject(server, recorder, mark, memory_limit)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            server.close()
            raw_c.close()

    def test_client_rejects_oversized_length_during_handshake(self):
        packet_size = MAX_PACKET_LENGTH + 4 + 8
        raw_s, raw_c = socket.socketpair()
        recorder = RecordingSocket(raw_c)
        client = Transport(recorder)
        try:
            client.start_client(event=threading.Event())
            banner = _read_line(raw_s)
            self.assertTrue(banner.startswith(b"SSH-2.0-"), banner)
            mark = len(recorder.recv_sizes)
            tracemalloc.start()
            raw_s.sendall(
                b"SSH-2.0-evil\r\n"
                + struct.pack(">I", packet_size)
                + b"\x00" * 4
            )
            drainer = threading.Thread(target=_drain, args=(raw_s,))
            drainer.daemon = True
            drainer.start()
            self._wait_for_reject(client, recorder, mark, 192 * 1024)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            client.close()
            raw_s.close()

    def test_negotiated_gcm_rejects_oversized_length_before_auth(self):
        self._exercise_negotiated(
            ciphers=("aes128-gcm@openssh.com",),
            digests=("hmac-sha2-256",),
            expected_cipher="aes128-gcm@openssh.com",
        )

    def test_negotiated_etm_rejects_oversized_length_before_auth(self):
        self._exercise_negotiated(
            ciphers=("aes128-ctr",),
            digests=("hmac-sha2-256-etm@openssh.com",),
            expected_cipher="aes128-ctr",
        )

    def _exercise_negotiated(self, ciphers, digests, expected_cipher):
        raw_s, raw_c = socket.socketpair()
        recorder = RecordingSocket(raw_s)
        server = Transport(recorder)
        client = Transport(raw_c)
        try:
            for transport in (server, client):
                opts = transport.get_security_options()
                opts.ciphers = ciphers
                opts.digests = digests
            server.add_server_key(self.host_key)
            server_done = threading.Event()
            client_done = threading.Event()
            server.start_server(event=server_done, server=ServerInterface())
            client.start_client(event=client_done)
            self.assertTrue(server_done.wait(10))
            self.assertTrue(client_done.wait(10))
            self.assertTrue(server.is_active())
            self.assertEqual(expected_cipher, server.remote_cipher)
            # Authenticated user auth has not happened. The length field is
            # still under the attacker's control for EtM and AES-GCM.
            self.assertFalse(server.is_authenticated())
            packet_size = MAX_PACKET_LENGTH + 64
            mark = len(recorder.recv_sizes)
            tracemalloc.start()
            raw_c.sendall(struct.pack(">I", packet_size) + b"\x00" * 12)
            self._wait_for_reject(server, recorder, mark, 192 * 1024)
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            server.close()
            client.close()
            raw_c.close()
