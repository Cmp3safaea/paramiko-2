# Copyright (C) 2026 Paramiko contributors
#
# This file is part of paramiko.
#
# Paramiko is free software; you can redistribute it and/or modify it under the
# terms of the GNU Lesser General Public License as published by the Free
# Software Foundation; either version 2.1 of the License, or (at your option)
# any later version.

"""
Bounds for keyboard-interactive prompt and response counts.

A peer can put a 32-bit count in SSH_MSG_USERAUTH_INFO_RESPONSE (server) or
SSH_MSG_USERAUTH_INFO_REQUEST (client). The transport thread must not walk
that count without a small cap. Info responses must be ignored unless this
server has an interactive challenge outstanding, and an over-cap count must
disconnect that peer.

These tests are expected to fail until that behavior exists.
"""

import sys
import threading
import time
from contextlib import contextmanager
from unittest.mock import patch

from paramiko import (
    AUTH_FAILED,
    AUTH_SUCCESSFUL,
    AuthHandler,
    Message,
)
from paramiko.common import (
    cMSG_USERAUTH_INFO_REQUEST,
    cMSG_USERAUTH_INFO_RESPONSE,
    cMSG_USERAUTH_REQUEST,
)
from paramiko.message import Message as MessageClass
from paramiko.server import InteractiveQuery

from ._util import server


# Maximum prompt or response fields a peer may ask this implementation to walk.
# Counts above this are a disconnect, not a truncated query.
MAX_INTERACTIVE_FIELDS = 32
UINT32_MAX = 2**32 - 1
# Large enough that walking it is the bug, small enough for the test to finish.
OVER_CAP = 100_000


class _SpinGuard(Exception):
    """Raised by the test if product code walks past the cap.

    Product code has no such guard. This only keeps a multi-billion-iteration
    count from wedging the test process.
    """


def _frame_is(name):
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_name == name:
            return True
        frame = frame.f_back
    return False


@contextmanager
def _count_fields(method_name, parser_name, counter, abort_after):
    """Count Message reads performed by one auth parser.

    ``abort_after`` stops the parse after that many counted reads so a
    uint32 count cannot spin until the timeout. A correct cap never reaches it.
    """
    original = getattr(MessageClass, method_name)

    def wrapper(self, *args, **kwargs):
        if _frame_is(parser_name):
            with counter["lock"]:
                counter["n"] += 1
                n = counter["n"]
            if abort_after is not None and n > abort_after:
                counter["aborted"] = True
                raise _SpinGuard(parser_name)
        return original(self, *args, **kwargs)

    with patch.object(MessageClass, method_name, wrapper):
        yield counter


def _counter():
    return {"n": 0, "aborted": False, "lock": threading.Lock()}


@contextmanager
def _watch_parser(method_name):
    """Record that the real parser ran, without replacing its body."""
    entered = []
    finished = []
    original = getattr(AuthHandler, method_name)

    def wrapper(self, message):
        entered.append(True)
        try:
            return original(self, message)
        finally:
            finished.append(True)

    with patch.object(AuthHandler, method_name, wrapper):
        yield entered, finished


def _wait(predicate, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def _userauth_interactive(username):
    message = Message()
    message.add_byte(cMSG_USERAUTH_REQUEST)
    message.add_string(username)
    message.add_string("ssh-connection")
    message.add_string("keyboard-interactive")
    # Language tag, then submethods, as in _parse_service_accept.
    message.add_string("")
    message.add_string("")
    return message


def _info_response(count, second_count=None, strings=None):
    """Build SSH_MSG_USERAUTH_INFO_RESPONSE.

    ``second_count``, when set, is a raw uint32 placed where a correct parser
    reads the first response string. A fix that checks one count and then
    reads the count again would loop on this second value.
    """
    message = Message()
    message.add_byte(cMSG_USERAUTH_INFO_RESPONSE)
    message.add_int(count)
    if second_count is not None:
        message.add_int(second_count)
    for item in strings or ():
        message.add_string(item)
    return message


def _info_request(prompt_count, second_count=None):
    message = Message()
    message.add_byte(cMSG_USERAUTH_INFO_REQUEST)
    message.add_string("title")
    message.add_string("instructions")
    message.add_string(b"")
    message.add_int(prompt_count)
    if second_count is not None:
        message.add_int(second_count)
    return message


def _offer_challenge(tc, ts):
    """Complete a real keyboard-interactive challenge from the server.

    Returns once ``_interactive_query`` has sent the info request, which is
    the state a later fix must treat as an outstanding challenge.
    """
    sent = threading.Event()
    original = ts.auth_handler._interactive_query

    def wrapped(query):
        original(query)
        sent.set()

    ts.auth_handler._interactive_query = wrapped
    tc._send_message(_userauth_interactive("commie"))
    assert sent.wait(5), "server never issued an interactive challenge"
    return original


def _accept_any_response(ts):
    """Application callback that would authenticate if Paramiko invoked it."""
    calls = []

    def check(responses):
        calls.append(list(responses))
        return AUTH_SUCCESSFUL

    ts.server_object.check_auth_interactive_response = check
    return calls


def _begin_challenge(ts, prompts):
    def check(username, submethods):
        query = InteractiveQuery("password", "enter")
        for prompt in prompts:
            query.add_prompt(prompt, False)
        return query

    ts.server_object.check_auth_interactive = check


def test_unsolicited_info_response_is_ignored():
    """An info response with no outstanding challenge must not authenticate."""
    with server(defer=True) as (tc, ts):
        assert ts.auth_handler is not None
        assert not ts.is_authenticated()
        calls = _accept_any_response(ts)
        reads = _counter()
        with _watch_parser("_parse_userauth_info_response") as (entered, done):
            with _count_fields(
                "get_text",
                "_parse_userauth_info_response",
                reads,
                abort_after=None,
            ):
                tc._send_message(_info_response(1, strings=("cat",)))
                assert _wait(lambda: done), "response parser did not return"
        assert entered, "info response never reached the server auth handler"
        assert calls == []
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert not reads["aborted"]
        assert ts.is_active()
        assert not ts.is_authenticated()
        assert (
            tc.auth_password(username="slowdive", password="pygmalion") == []
        )
        assert ts.is_authenticated()


def test_unsolicited_over_cap_response_does_not_spin():
    """A huge info response before any challenge must not walk the count."""
    with server(defer=True) as (tc, ts):
        assert ts.auth_handler is not None
        assert not ts.is_authenticated()
        calls = _accept_any_response(ts)
        reads = _counter()
        with _watch_parser("_parse_userauth_info_response") as (entered, done):
            with _count_fields(
                "get_text",
                "_parse_userauth_info_response",
                reads,
                abort_after=None,
            ):
                tc._send_message(
                    _info_response(OVER_CAP, second_count=OVER_CAP)
                )
                assert _wait(lambda: done), "response parser did not return"
        assert entered, "info response never reached the server auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert calls == []
        assert not ts.is_authenticated()
        # No challenge is outstanding, so the message may be ignored or the
        # over-cap count may disconnect. Either way the thread must be free.
        if ts.is_active():
            assert (
                tc.auth_password(username="slowdive", password="pygmalion")
                == []
            )


def test_unsolicited_uint32_response_does_not_spin():
    """Attack count 2**32-1 must not run on the transport thread."""
    with server(defer=True) as (tc, ts):
        calls = _accept_any_response(ts)
        reads = _counter()
        with _watch_parser("_parse_userauth_info_response") as (entered, done):
            with _count_fields(
                "get_text",
                "_parse_userauth_info_response",
                reads,
                abort_after=MAX_INTERACTIVE_FIELDS,
            ):
                tc._send_message(
                    _info_response(UINT32_MAX, second_count=OVER_CAP)
                )
                assert _wait(
                    lambda: done or reads["aborted"] or not ts.is_active()
                ), "response parser did not return"
        assert entered, "info response never reached the server auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert not reads["aborted"]
        assert calls == []
        assert not ts.is_authenticated()
        if ts.is_active():
            assert (
                tc.auth_password(username="slowdive", password="pygmalion")
                == []
            )


def test_over_cap_response_during_challenge_disconnects():
    """A count above the cap during a real challenge disconnects the peer."""
    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, ["Password"])
        calls = _accept_any_response(ts)
        _offer_challenge(tc, ts)
        reads = _counter()
        with _watch_parser("_parse_userauth_info_response") as (entered, done):
            with _count_fields(
                "get_text",
                "_parse_userauth_info_response",
                reads,
                abort_after=None,
            ):
                tc._send_message(
                    _info_response(
                        MAX_INTERACTIVE_FIELDS + 1, second_count=OVER_CAP
                    )
                )
                assert _wait(lambda: done), "response parser did not return"
        assert entered, "info response never reached the server auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert calls == []
        assert not ts.is_authenticated()
        assert not ts.is_active()


def test_uint32_response_during_challenge_disconnects():
    """2**32-1 responses during a challenge disconnect without spinning."""
    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, ["Password"])
        calls = _accept_any_response(ts)
        _offer_challenge(tc, ts)
        reads = _counter()
        with _watch_parser("_parse_userauth_info_response") as (entered, done):
            with _count_fields(
                "get_text",
                "_parse_userauth_info_response",
                reads,
                abort_after=MAX_INTERACTIVE_FIELDS,
            ):
                tc._send_message(
                    _info_response(UINT32_MAX, second_count=OVER_CAP)
                )
                assert _wait(
                    lambda: done or reads["aborted"] or not ts.is_active()
                ), "response parser did not return"
        assert entered, "info response never reached the server auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert not reads["aborted"]
        assert calls == []
        assert not ts.is_authenticated()
        assert not ts.is_active()


def test_response_at_cap_still_authenticates():
    """A challenge with the maximum legal number of prompts still succeeds."""
    prompts = ["Password"] * MAX_INTERACTIVE_FIELDS
    answers = ["cat"] * MAX_INTERACTIVE_FIELDS

    def handler(title, instructions, received):
        assert len(received) == MAX_INTERACTIVE_FIELDS
        return list(answers)

    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, prompts)

        def check(responses):
            if list(responses) == answers:
                return AUTH_SUCCESSFUL
            return AUTH_FAILED

        ts.server_object.check_auth_interactive_response = check
        assert tc.auth_interactive("commie", handler) == []
        assert tc.is_authenticated()
        assert ts.is_authenticated()


def _run_client_auth(tc, handler):
    box = {}

    def run():
        try:
            box["value"] = tc.auth_interactive("commie", handler)
        except Exception as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    return thread, box


def test_over_cap_info_request_disconnects_client():
    """A server that sends too many prompts must not pin the client thread."""
    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, ["Password"])
        seen = []

        def handler(title, instructions, prompts):
            seen.append(len(prompts))
            return ["cat"] * len(prompts)

        def evil(query):
            ts._send_message(
                _info_request(
                    MAX_INTERACTIVE_FIELDS + 1, second_count=OVER_CAP
                )
            )

        ts.auth_handler._interactive_query = evil
        tc.auth_timeout = 5
        reads = _counter()
        with _watch_parser("_parse_userauth_info_request") as (entered, done):
            with _count_fields(
                "get_boolean",
                "_parse_userauth_info_request",
                reads,
                abort_after=None,
            ):
                thread, box = _run_client_auth(tc, handler)
                assert _wait(lambda: done), "request parser did not return"
                thread.join(5)
        assert entered, "info request never reached the client auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert seen == []
        assert not tc.is_active()
        assert "value" not in box


def test_uint32_info_request_does_not_spin_client():
    """A prompt count of 2**32-1 must not be walked by the client."""
    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, ["Password"])
        seen = []

        def handler(title, instructions, prompts):
            seen.append(len(prompts))
            return ["cat"] * len(prompts)

        def evil(query):
            ts._send_message(
                _info_request(UINT32_MAX, second_count=OVER_CAP)
            )

        ts.auth_handler._interactive_query = evil
        tc.auth_timeout = 5
        reads = _counter()
        with _watch_parser("_parse_userauth_info_request") as (entered, done):
            with _count_fields(
                "get_boolean",
                "_parse_userauth_info_request",
                reads,
                abort_after=MAX_INTERACTIVE_FIELDS,
            ):
                thread, box = _run_client_auth(tc, handler)
                assert _wait(
                    lambda: done or reads["aborted"] or not tc.is_active()
                ), "request parser did not return"
                thread.join(5)
        assert entered, "info request never reached the client auth handler"
        assert reads["n"] <= MAX_INTERACTIVE_FIELDS
        assert not reads["aborted"]
        assert seen == []
        assert not tc.is_active()
        assert "value" not in box


def test_info_request_at_cap_still_authenticates():
    """The client still answers a challenge of the maximum legal size."""
    prompts = ["Password"] * MAX_INTERACTIVE_FIELDS
    answers = ["cat"] * MAX_INTERACTIVE_FIELDS

    def handler(title, instructions, received):
        assert [text for text, echo in received] == prompts
        return list(answers)

    with server(defer=True) as (tc, ts):
        _begin_challenge(ts, prompts)

        def check(responses):
            if list(responses) == answers:
                return AUTH_SUCCESSFUL
            return AUTH_FAILED

        ts.server_object.check_auth_interactive_response = check
        assert tc.auth_interactive("commie", handler) == []
        assert tc.is_authenticated()
        assert ts.is_authenticated()
