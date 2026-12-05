"""
Spec for diffie-hellman-group-exchange-sha256 parameter checks.

A remote server chooses the modulus and generator in the clear, and the
client's default preferences select that exchange ahead of the fixed
2048-bit group14 method when the server offers both. The client must
reject a modulus shorter than the 2048-bit minimum it requested, and a
generator outside 2 .. p-2, before it sends its public value, installs a
shared secret, or derives session keys.

These tests fail while that acceptance is still present.
"""

import threading

import pytest

from paramiko import RSAKey, Transport
from paramiko.kex_gex import (
    KexGexSHA256,
    c_MSG_KEXDH_GEX_REPLY,
)
from paramiko.kex_group14 import KexGroup14SHA256
from paramiko.message import Message
from paramiko.ssh_exception import SSHException

from ._loop import LoopSocket
from ._util import TestServer, _support


# RFC 3526 section 2, the 1024-bit MODP group.
_OAKLEY_1024 = int(
    "FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD1"
    "29024E088A67CC74020BBEA63B139B22514A08798E3404DD"
    "EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245"
    "E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED"
    "EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE65381"
    "FFFFFFFFFFFFFFFF",
    16,
)
# Square of 2**1024. Bit length is 2049, so a size floor of 2048 does
# not reject it, but g = 0 makes the shared secret identically 0 for
# every honest client exponent greater than 1 when f is 2**1024.
_G0_FACTOR = 1 << 1024
_G0_P = _G0_FACTOR * _G0_FACTOR

_GEX = "diffie-hellman-group-exchange-sha256"
_GROUP14 = "diffie-hellman-group14-sha256"


class _Unseen:
    def __repr__(self):
        return "UNSEEN"


_UNSEEN = _Unseen()


class _ChosenModulus:
    """Server stand-in: the attacker picks p and g."""

    def __init__(self, generator, modulus):
        self._generator = generator
        self._modulus = modulus

    def get_modulus(self, min_bits, prefer, max_bits):
        return self._generator, self._modulus


class _Outcome:
    def __init__(self):
        self.exc = None
        self.active = None
        self.initial_kex_done = None
        self.client_kex = []
        self.client_Ks = []
        self.client_derived = []
        self.client_group = None
        self.server_saw_e = _UNSEEN
        self.transcript = None


def _describe_generator(generator, modulus):
    if generator == 0:
        return "0"
    if generator == 1:
        return "1"
    if modulus is not None and generator == modulus - 1:
        return "p-1"
    if modulus is not None and generator == modulus + 1:
        return "p+1"
    if generator < 16:
        return str(generator)
    return "{} bits".format(generator.bit_length())


def _describe_secret(secret, modulus):
    if secret in (0, 1):
        return str(secret)
    if modulus is not None and secret == modulus - 1:
        return "p-1"
    return "<{}-bit integer>".format(secret.bit_length())


def _problems(outcome):
    problems = []
    if outcome.client_kex != [_GEX]:
        problems.append(
            "negotiated kex {!r}, want [{}]".format(outcome.client_kex, _GEX)
        )
    if outcome.exc is None:
        problems.append("client completed key exchange")
    elif not isinstance(outcome.exc, SSHException):
        problems.append(
            "client failed with {}: {}".format(
                type(outcome.exc).__name__, outcome.exc
            )
        )
    if outcome.initial_kex_done:
        problems.append("initial key exchange was marked done")
    if outcome.active:
        problems.append("client transport stayed active")
    if outcome.client_Ks:
        modulus = None
        if outcome.client_group is not None:
            modulus = outcome.client_group[0]
        shown = ", ".join(
            _describe_secret(secret, modulus) for secret in outcome.client_Ks
        )
        problems.append("client installed shared secret {}".format(shown))
    if outcome.client_derived:
        problems.append(
            "client derived {} session-key block(s)".format(
                len(outcome.client_derived)
            )
        )
    if outcome.server_saw_e is not _UNSEEN:
        problems.append(
            "client sent its DH public value ({})".format(
                _describe_secret(
                    outcome.server_saw_e,
                    None
                    if outcome.client_group is None
                    else outcome.client_group[0],
                )
            )
        )
    group = outcome.client_group
    if group is not None and group[2] is not None:
        modulus, generator, _public = group
        problems.append(
            "client accepted p ({} bits) and g={} and computed e".format(
                modulus.bit_length(),
                _describe_generator(generator, modulus),
            )
        )
    return problems


def _hostile_group_reply(kex, message):
    """
    Malicious server reply for generator 0.

    An honest ``pow(0, y, p)`` yields f = 0, which the client's f range
    check discards. This follows the server reply in
    ``KexGexSHA256._parse_kexdh_gex_init`` but chooses f = 2**1024 so
    that K = f^x mod p is 0 for every client exponent x > 1, and signs
    that K with the real host key.
    """
    kex.e = message.get_mpint()
    kex.f = _G0_FACTOR
    shared = 0
    key = kex.transport.get_server_key().asbytes()
    exchange = Message()
    exchange.add(
        kex.transport.remote_version,
        kex.transport.local_version,
        kex.transport.remote_kex_init,
        kex.transport.local_kex_init,
        key,
    )
    if not kex.old_style:
        exchange.add_int(kex.min_bits)
    exchange.add_int(kex.preferred_bits)
    if not kex.old_style:
        exchange.add_int(kex.max_bits)
    exchange.add_mpint(kex.p)
    exchange.add_mpint(kex.g)
    exchange.add_mpint(kex.e)
    exchange.add_mpint(kex.f)
    exchange.add_mpint(shared)
    digest = kex.hash_algo(exchange.asbytes()).digest()
    kex.transport._set_K_H(shared, digest)
    signature = kex.transport.get_server_key().sign_ssh_data(
        digest, kex.transport.host_key_type
    )
    reply = Message()
    reply.add_byte(c_MSG_KEXDH_GEX_REPLY)
    reply.add_string(key)
    reply.add_mpint(kex.f)
    reply.add_string(signature)
    kex.transport._send_message(reply)
    kex.transport._activate_outbound()


def _handshake(generator, modulus, hostile_zero=False):
    """
    Drive a real client ``Transport`` against a server that offers
    group-exchange and group14, and that sends ``generator`` / ``modulus``.
    """
    outcome = _Outcome()
    orig_gex_start = KexGexSHA256.start_kex
    orig_group14_start = KexGroup14SHA256.start_kex
    orig_group = KexGexSHA256._parse_kexdh_gex_group
    orig_init = KexGexSHA256._parse_kexdh_gex_init
    orig_set_k_h = Transport._set_K_H
    orig_compute = Transport._compute_key
    orig_verify = Transport._verify_key

    def gex_start(self, *args, **kwargs):
        if not self.transport.server_mode:
            outcome.client_kex.append(self.name)
        return orig_gex_start(self, *args, **kwargs)

    def group14_start(self, *args, **kwargs):
        if not self.transport.server_mode:
            outcome.client_kex.append(self.name)
        return orig_group14_start(self, *args, **kwargs)

    def parse_group(self, message):
        try:
            return orig_group(self, message)
        finally:
            if not self.transport.server_mode and self.p is not None:
                outcome.client_group = (self.p, self.g, self.e)

    def parse_init(self, message):
        try:
            if (
                hostile_zero
                and self.transport.server_mode
                and self.g == 0
                and self.p == _G0_P
            ):
                return _hostile_group_reply(self, message)
            return orig_init(self, message)
        finally:
            if self.transport.server_mode and self.e is not None:
                outcome.server_saw_e = self.e

    def set_k_h(self, shared, digest):
        orig_set_k_h(self, shared, digest)
        if not self.server_mode:
            outcome.client_Ks.append(shared)

    def compute_key(self, ident, nbytes):
        material = orig_compute(self, ident, nbytes)
        if not self.server_mode:
            outcome.client_derived.append((ident, material))
        return material

    def verify_key(self, host_key, signature):
        if not self.server_mode and self.kex_engine is not None:
            kex = self.kex_engine
            outcome.transcript = {
                "local_version": self.local_version,
                "remote_version": self.remote_version,
                "local_kex_init": self.local_kex_init,
                "remote_kex_init": self.remote_kex_init,
                "host_key": host_key,
                "min_bits": kex.min_bits,
                "preferred_bits": kex.preferred_bits,
                "max_bits": kex.max_bits,
                "old_style": kex.old_style,
                "p": kex.p,
                "g": kex.g,
                "e": kex.e,
                "f": kex.f,
                "K": self.K,
                "H": self.H,
            }
        return orig_verify(self, host_key, signature)

    KexGexSHA256.start_kex = gex_start
    KexGroup14SHA256.start_kex = group14_start
    KexGexSHA256._parse_kexdh_gex_group = parse_group
    KexGexSHA256._parse_kexdh_gex_init = parse_init
    Transport._set_K_H = set_k_h
    Transport._compute_key = compute_key
    Transport._verify_key = verify_key

    socks = LoopSocket()
    sockc = LoopSocket()
    sockc.link(socks)
    client = Transport(sockc)
    server = Transport(socks)
    try:
        server.get_security_options().kex = (_GEX, _GROUP14)
        server._modulus_pack = _ChosenModulus(generator, modulus)
        host_key = RSAKey.from_private_key_file(_support("rsa.key"))
        server.add_server_key(host_key)
        server.start_server(threading.Event(), TestServer())
        client.connect(hostkey=RSAKey(data=host_key.asbytes()))
    except Exception as exc:
        outcome.exc = exc
    finally:
        outcome.active = client.active
        outcome.initial_kex_done = client.initial_kex_done
        client.close()
        server.close()
        socks.close()
        sockc.close()
        KexGexSHA256.start_kex = orig_gex_start
        KexGroup14SHA256.start_kex = orig_group14_start
        KexGexSHA256._parse_kexdh_gex_group = orig_group
        KexGexSHA256._parse_kexdh_gex_init = orig_init
        Transport._set_K_H = orig_set_k_h
        Transport._compute_key = orig_compute
        Transport._verify_key = orig_verify
    return outcome


def _assert_refused(outcome):
    problems = _problems(outcome)
    assert not problems, "; ".join(problems)


def test_default_client_rejects_1024_bit_group_offered_with_group14():
    """
    Server offers group-exchange and group14. The default client list
    selects group-exchange. A 1024-bit prime must not be used.
    """
    assert _OAKLEY_1024.bit_length() == 1024
    outcome = _handshake(2, _OAKLEY_1024)
    _assert_refused(outcome)


def test_client_rejects_modulus_below_requested_2048_minimum():
    """2047 bits is above the hardcoded 1024 floor and below the request."""
    modulus = (1 << 2046) | 1
    assert modulus.bit_length() == 2047
    outcome = _handshake(2, modulus)
    _assert_refused(outcome)


@pytest.mark.parametrize(
    "generator_for",
    ["one", "p_minus_one", "p_plus_one"],
)
def test_client_rejects_degenerate_generator_on_2048_bit_modulus(
    generator_for,
):
    """
    Group14's prime is 2048 bits, so only the generator is unacceptable.
    g = p+1 collapses to 1, and g = p-1 collapses to a one-bit secret.
    """
    modulus = KexGroup14SHA256.P
    assert modulus.bit_length() == 2048
    if generator_for == "one":
        generator = 1
    elif generator_for == "p_minus_one":
        generator = modulus - 1
    else:
        generator = modulus + 1
    outcome = _handshake(generator, modulus)
    _assert_refused(outcome)


def test_client_rejects_generator_zero_before_any_use():
    """
    g = 0 on a 2049-bit modulus. The server signs f = 2**1024, for which
    the shared secret is 0. Refusal must happen before that secret is
    installed or the client's public value is sent.
    """
    assert _G0_P.bit_length() == 2049
    assert pow(_G0_FACTOR, 2, _G0_P) == 0
    outcome = _handshake(0, _G0_P, hostile_zero=True)
    _assert_refused(outcome)


def test_client_still_completes_2048_bit_group_with_generator_two():
    """A group that meets the stated minimum still negotiates."""
    modulus = KexGroup14SHA256.P
    assert modulus.bit_length() >= 2048
    outcome = _handshake(KexGroup14SHA256.G, modulus)
    assert outcome.exc is None, outcome.exc
    assert outcome.initial_kex_done is True
    assert outcome.active is True
    assert outcome.client_kex == [_GEX]
    assert outcome.transcript is not None
    assert outcome.transcript["p"].bit_length() >= 2048
    assert outcome.transcript["g"] == 2
    assert outcome.client_Ks
    secret = outcome.client_Ks[0]
    assert secret not in (0, 1)
    assert secret.bit_length() > 256
    assert outcome.client_derived
    assert outcome.server_saw_e is not _UNSEEN
