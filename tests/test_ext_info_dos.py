"""
Denial of service via an uncapped SSH extension-info count.

These tests are expected to fail until the transport rejects an extension-info
count above a small limit and the message parser stops inventing bytes past
the end of a packet. A short field must raise `.SSHException` so the
connection aborts, instead of returning zeros that keep a count loop running.

A handful of real extensions (up to ``MAX_EXTENSIONS``) must still parse.
``MAX_EXTENSIONS`` is the most a fix may treat as legitimate.
"""

import logging
import struct
import subprocess
import sys
import time

from pytest import mark, raises

from paramiko.agent import AgentSSH, SSH2_AGENT_IDENTITIES_ANSWER
from paramiko.auth_handler import AuthHandler
from paramiko.common import (
    AUTH_FAILED,
    cMSG_EXT_INFO,
    zero_byte,
)
from paramiko.message import Message
from paramiko.sftp import CMD_HANDLE, CMD_NAME, CMD_SETSTAT
from paramiko.sftp_attr import SFTPAttributes
from paramiko.sftp_client import SFTPClient
from paramiko.sftp_server import SFTPServer
from paramiko.ssh_exception import SSHException
from paramiko.transport import Transport

from ._util import server

# Real extension-info payloads carry a handful of names. Anything above this
# is the unbounded count the peer is not allowed to impose.
MAX_EXTENSIONS = 256
# Large enough that a padding-driven loop is obvious, small enough that a
# vulnerable run finishes and fails the assertion instead of hanging teardown.
HUGE_COUNT = 2**20
UINT32_MAX = 0xFFFFFFFF


def _ext_info_message(count, pairs=None):
    message = Message()
    message.add_byte(cMSG_EXT_INFO)
    message.add_int(count)
    for name, value in pairs or ():
        message.add_string(name)
        message.add_string(value)
    return message


def _session_kwargs(strict):
    if strict:
        return {}
    disabled = {"strict_kex": False}
    return {"client_init": disabled, "server_init": disabled}


def _wait_until(predicate, timeout=3.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _send_and_wait(sender, peer, message, settle):
    """
    Send ``message`` and wait until ``peer`` drops or ``settle`` is true.

    ``settle`` distinguishes a vulnerable parse (extensions were stored)
    from a peer that has not read the packet yet.
    """
    sender._send_message(message)
    _wait_until(
        lambda: (not peer.is_active()) or settle(),
        timeout=3.0,
    )


class TestExtensionInfoCount:
    @mark.parametrize("strict", [True, False])
    def test_zero_and_small_counts_still_parse(self, strict):
        with server(defer=True, **_session_kwargs(strict)) as (client, srv):
            assert srv.initial_kex_done
            assert not srv.is_authenticated()
            srv.server_extensions = {"stale": b"1"}
            _send_and_wait(
                client,
                srv,
                _ext_info_message(0),
                lambda: srv.server_extensions == {},
            )
            assert srv.is_active()
            assert srv.saved_exception is None
            assert srv.server_extensions == {}

            pairs = [(f"ext-{i}", f"v{i}") for i in range(4)]
            _send_and_wait(
                client,
                srv,
                _ext_info_message(4, pairs),
                lambda: "ext-0" in srv.server_extensions,
            )
            assert srv.is_active()
            assert srv.saved_exception is None
            assert srv.server_extensions == {
                name: value.encode("ascii") for name, value in pairs
            }
            assert not srv.is_authenticated()

    @mark.parametrize("strict", [True, False])
    def test_truncated_extension_info_aborts(self, strict):
        # Count claims one extension, but the packet ends there. The parser
        # must not invent a zero-length name and value.
        with server(defer=True, **_session_kwargs(strict)) as (client, srv):
            assert not srv.is_authenticated()
            _send_and_wait(
                client,
                srv,
                _ext_info_message(1),
                lambda: srv.server_extensions != {},
            )
            assert not srv.is_active()
            assert isinstance(srv.saved_exception, SSHException)
            assert srv.server_extensions == {}

    @mark.parametrize("strict", [True, False])
    def test_huge_empty_extension_info_aborts(self, strict):
        with server(defer=True, **_session_kwargs(strict)) as (client, srv):
            assert srv.initial_kex_done
            assert not srv.is_authenticated()
            started = time.perf_counter()
            _send_and_wait(
                client,
                srv,
                _ext_info_message(HUGE_COUNT),
                lambda: srv.server_extensions != {},
            )
            elapsed = time.perf_counter() - started
            assert elapsed < 2.0
            assert not srv.is_active()
            assert isinstance(srv.saved_exception, SSHException)
            assert srv.server_extensions == {}

    @mark.parametrize("strict", [True, False])
    def test_extension_count_above_small_limit_aborts(self, strict):
        # Every field is present, so a short-read check alone must not accept
        # this. The declared count itself has to be bounded.
        count = MAX_EXTENSIONS + 1
        pairs = [(f"n{i}", "v") for i in range(count)]
        with server(defer=True, **_session_kwargs(strict)) as (client, srv):
            assert not srv.is_authenticated()
            _send_and_wait(
                client,
                srv,
                _ext_info_message(count, pairs),
                lambda: srv.server_extensions != {},
            )
            assert not srv.is_active()
            assert isinstance(srv.saved_exception, SSHException)
            assert srv.server_extensions == {}

    @mark.parametrize("count", [1, HUGE_COUNT])
    def test_client_rejects_bad_extension_info(self, count):
        # The same handler runs for a server peer. A second extension-info
        # after key exchange must not replace the real extensions or pin the
        # client thread.
        with server(defer=True) as (client, srv):
            assert client.initial_kex_done
            assert not client.is_authenticated()
            # The server's own extension-info is sent just after NEWKEYS and
            # can land slightly after the handshake event.
            assert _wait_until(lambda: bool(client.server_extensions))
            before = dict(client.server_extensions)
            started = time.perf_counter()
            _send_and_wait(
                srv,
                client,
                _ext_info_message(count),
                lambda: client.server_extensions != before,
            )
            assert time.perf_counter() - started < 2.0
            assert not client.is_active()
            assert isinstance(client.saved_exception, SSHException)
            assert client.server_extensions == before

    def test_uint32_max_count_raises_without_spinning(self):
        script = r"""
import struct, sys
from paramiko.message import Message
from paramiko.ssh_exception import SSHException
from paramiko.transport import Transport

class Sink:
    def __init__(self):
        self.server_extensions = {}
    def _log(self, *args, **kwargs):
        pass

message = Message(struct.pack(">I", 0xFFFFFFFF))
try:
    Transport._parse_ext_info(Sink(), message)
except SSHException:
    sys.exit(0)
except Exception:
    sys.exit(1)
sys.exit(2)
"""
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise AssertionError(
                "parsing a maximum 32-bit extension count did not finish"
            )
        assert proc.returncode == 0


class TestShortPacketFields:
    def test_short_and_partial_fields_raise(self):
        empty = Message(b"")
        for read in (
            lambda m: m.get_byte(),
            lambda m: m.get_boolean(),
            lambda m: m.get_int(),
            lambda m: m.get_int64(),
            lambda m: m.get_adaptive_int(),
            lambda m: m.get_string(),
            lambda m: m.get_text(),
            lambda m: m.get_binary(),
            lambda m: m.get_mpint(),
            lambda m: m.get_list(),
            lambda m: m.get_bytes(4),
            lambda m: m.get_bytes(1 << 20),
        ):
            with raises(SSHException):
                read(empty)

        partial = Message(b"\xff\xff")
        with raises(SSHException):
            partial.get_int()

        # Declared string length is 5, but only 2 bytes follow.
        declared = Message(b"\x00\x00\x00\x05ab")
        with raises(SSHException):
            declared.get_string()
        declared = Message(b"\x00\x00\x00\x05ab")
        with raises(SSHException):
            declared.get_text()

    def test_exact_and_empty_fields_still_parse(self):
        message = Message(b"")
        assert message.get_bytes(0) == b""

        message = Message(b"\x00\x00\x00\x00")
        assert message.get_mpint() == 0

        message = Message(b"\x00\x00\x00\x05hello\x00\x00\x00\x03cat")
        assert message.get_text() == "hello"
        assert message.get_string() == b"cat"

        message = Message(zero_byte + b"\x01")
        assert message.get_boolean() is False
        assert message.get_boolean() is True

        message = Message(b"\x00\x00\x00\x2a")
        assert message.get_int() == 42


class _FakeTransport:
    def __init__(self, server_mode):
        self.server_mode = server_mode
        self.server_object = None
        self.messages = []

    def _log(self, *args, **kwargs):
        pass

    def _send_message(self, message):
        self.messages.append(message)

    def _auth_trigger(self):
        pass


class _Sock:
    def get_name(self):
        return "test"


class TestSiblingCountLoops:
    """
    Other peer-supplied counts use the same short-read loop.

    Ed25519Key private-key parsing is not covered: an empty key blob fails
    the key-type check on the first iteration, so that loop does not spin.
    SFTP readlink and realpath reject a count other than 1 without looping.
    """

    def test_sftp_extended_attributes_reject_a_short_count(self):
        message = Message()
        message.add_int(SFTPAttributes.FLAG_EXTENDED)
        message.add_int(1000)
        with raises(SSHException):
            SFTPAttributes._from_msg(message)

        ok = Message()
        ok.add_int(SFTPAttributes.FLAG_EXTENDED)
        ok.add_int(1)
        ok.add_string("user.mime")
        ok.add_string("text/plain")
        parsed = SFTPAttributes._from_msg(ok)
        assert parsed.attr == {b"user.mime": b"text/plain"}

    def test_sftp_server_setstat_rejects_a_short_count(self):
        sftp = SFTPServer.__new__(SFTPServer)
        sftp.logger = logging.getLogger("paramiko.sftp.test")
        sftp.ultra_debug = False
        sftp.sock = _Sock()
        sftp._send_status = lambda *args, **kwargs: None

        class Interface:
            def __init__(self):
                self.called = False

            def chattr(self, path, attr):
                self.called = True
                return 0

        sftp.server = Interface()
        message = Message()
        message.add_string("file")
        message.add_int(SFTPAttributes.FLAG_EXTENDED)
        message.add_int(1000)
        with raises(SSHException):
            sftp._process(CMD_SETSTAT, 1, message)
        assert sftp.server.called is False

    def _client(self):
        client = SFTPClient.__new__(SFTPClient)
        client._cwd = None
        client.logger = logging.getLogger("paramiko.sftp.test")
        client.ultra_debug = False
        client.sock = _Sock()
        return client

    def test_sftp_listdir_attr_rejects_a_short_name_count(self):
        client = self._client()
        handle = Message()
        handle.add_string(b"h")
        names = Message()
        names.add_int(1000)
        calls = {"n": 0}

        def _request(kind, *args):
            calls["n"] += 1
            if calls["n"] == 1:
                return CMD_HANDLE, handle
            if calls["n"] == 2:
                return CMD_NAME, names
            if calls["n"] == 3:
                raise EOFError()
            return CMD_HANDLE, Message()

        client._request = _request
        with raises(SSHException):
            client.listdir_attr(".")

    def test_sftp_listdir_iter_rejects_a_short_name_count(self):
        client = self._client()
        handle = Message()
        handle.add_string(b"h")
        body = Message()
        body.add_int(1)
        body.add_int(1000)
        reads = {"n": 0}

        def _request(kind, *args):
            return CMD_HANDLE, handle

        def _async_request(*args):
            return 1

        def _read_packet():
            reads["n"] += 1
            if reads["n"] == 1:
                return CMD_NAME, body.asbytes()
            raise EOFError()

        client._request = _request
        client._async_request = _async_request
        client._read_packet = _read_packet
        with raises(SSHException):
            list(client.listdir_iter(".", read_aheads=1))

    def test_keyboard_interactive_response_rejects_a_short_count(self):
        transport = _FakeTransport(server_mode=True)
        seen = {}

        class Server:
            def check_auth_interactive_response(self, responses):
                seen["n"] = len(responses)
                return AUTH_FAILED

            def get_allowed_auths(self, username):
                return "password"

        transport.server_object = Server()
        handler = AuthHandler(transport)
        message = Message()
        message.add_int(1000)
        with raises(SSHException):
            handler._parse_userauth_info_response(message)
        assert seen == {}

    def test_keyboard_interactive_request_rejects_a_short_count(self):
        transport = _FakeTransport(server_mode=False)
        seen = {}

        def interactive(title, instructions, prompts):
            seen["n"] = len(prompts)
            return []

        handler = AuthHandler(transport)
        handler.auth_method = "keyboard-interactive"
        handler.interactive_handler = interactive
        message = Message()
        message.add_string("title")
        message.add_string("instructions")
        message.add_string(b"")
        message.add_int(1000)
        with raises(SSHException):
            handler._parse_userauth_info_request(message)
        assert seen == {}
        assert transport.messages == []

    def test_agent_identity_list_rejects_a_short_count(self):
        payload = bytes([SSH2_AGENT_IDENTITIES_ANSWER]) + struct.pack(
            ">I", 200
        )
        blob = struct.pack(">I", len(payload)) + payload

        class Conn:
            def __init__(self):
                self.buf = blob

            def send(self, data):
                return len(data)

            def recv(self, n):
                chunk = self.buf[:n]
                self.buf = self.buf[n:]
                return chunk

            def close(self):
                pass

        agent = AgentSSH()
        with raises(SSHException):
            agent._connect(Conn())
        assert agent.get_keys() == ()
