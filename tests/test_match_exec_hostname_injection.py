"""
Hostname tokens in Match exec, and in ProxyCommand strings that invoke a
shell, must not be interpreted as shell syntax.

``SSHConfig.lookup`` substitutes the caller-supplied hostname for ``%h`` and
``%n`` and runs Match exec through invoke. ``ProxyCommand`` then executes a
configured command that can itself be a shell. A hostname containing shell
metacharacters must not run as an additional command, including when lookup
or the proxy process raises afterwards.

These tests fail while that substitution is still passed to a shell.
"""

import io
import shlex
import socket
import sys

import pytest

from paramiko import SSHConfig
from paramiko.proxy import ProxyCommand
from paramiko.util import lookup_ssh_host_config


def _path(path):
    text = str(path)
    allowed = set(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./-"
    )
    if not text or any(char not in allowed for char in text):
        raise AssertionError("refusing to embed an unsafe test path: " + text)
    return text


@pytest.fixture(autouse=True)
def stdin_is_a_real_stream(monkeypatch):
    # invoke.run mirrors sys.stdin. Pytest's capture object raises on read,
    # which aborts the runner after the shell has already started. An empty
    # in-memory stream is a normal non-interactive stdin.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))


def _lookup(config_text, hostname):
    try:
        return SSHConfig.from_text(config_text).lookup(hostname)
    except Exception:
        return None


def _assert_absent(marker):
    assert (
        not marker.exists()
    ), "hostname was executed as shell syntax while loading SSH config"


def _run_proxy(command):
    proxy = ProxyCommand(command)
    try:
        proxy.process.wait(timeout=5)
    finally:
        if proxy.process.poll() is None:
            proxy.process.kill()
            proxy.process.wait(timeout=5)


@pytest.fixture
def offline_names(monkeypatch):
    """Keep canonicalization from sending the lookup hostname to DNS."""

    def blocked(*args, **kwargs):
        raise socket.gaierror(socket.EAI_NONAME, "dns disabled in test")

    monkeypatch.setattr("paramiko.config.socket.gethostbyname", blocked)
    monkeypatch.setattr("paramiko.config.socket.getaddrinfo", blocked)
    monkeypatch.setattr(
        "paramiko.config.socket.getfqdn", lambda *args, **kwargs: "localhost"
    )


def _payloads(marker):
    quoted = shlex.quote(_path(marker))
    return {
        # The trailing comment keeps a second copy of this hostname, when
        # both %h and %n expand, from becoming another argument to touch.
        "semicolon": "zz; touch {} #".format(quoted),
        "and": "zz && touch {}".format(quoted),
        "pipe": "zz | touch {}".format(quoted),
        "substitution": "$(touch {})".format(quoted),
        "backticks": "`touch {}`".format(quoted),
        "newline": "zz\ntouch {}".format(quoted),
    }


class TestMatchExecHostnameInjection:
    def test_benign_hostname_still_runs_the_configured_command(self, tmp_path):
        marker = tmp_path / "expected"
        # %h is an extra argument so a safe hostname is still expanded, and
        # the only file the command creates is the marker.
        config = (
            'Match exec "bash -c \\"touch {}\\" %h"\n'.format(_path(marker))
            + "    User matched\n"
        )
        result = SSHConfig.from_text(config).lookup("good-host")
        assert marker.is_file()
        assert result["user"] == "matched"

    @pytest.mark.parametrize(
        "kind",
        [
            "semicolon",
            "and",
            "pipe",
            "substitution",
            "backticks",
            "newline",
        ],
    )
    def test_percent_h_is_not_shell_syntax(self, tmp_path, kind):
        marker = tmp_path / kind
        hostname = _payloads(marker)[kind]
        config = 'Match exec "true %h"\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    @pytest.mark.parametrize(
        "kind",
        [
            "semicolon",
            "substitution",
            "newline",
        ],
    )
    def test_percent_n_is_not_shell_syntax(self, tmp_path, kind):
        marker = tmp_path / kind
        hostname = _payloads(marker)[kind]
        config = 'Match exec "true %n"\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_percent_n_ignores_a_safe_configured_hostname(self, tmp_path):
        marker = tmp_path / "via-n"
        hostname = _payloads(marker)["semicolon"]
        config = (
            "Host *\n"
            "    HostName safe.example\n"
            "\n"
            'Match exec "true %n"\n'
            "    User matched\n"
        )
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_both_hostname_tokens_in_one_command(self, tmp_path):
        marker = tmp_path / "both"
        hostname = _payloads(marker)["semicolon"]
        config = 'Match exec "true %h %n"\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_single_quotes_around_the_token_do_not_stop_injection(
        self, tmp_path
    ):
        marker = tmp_path / "quoted"
        hostname = "zz'; touch {}; '".format(shlex.quote(_path(marker)))
        config = """Match exec \"true '%h'\"\n    User matched\n"""
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_double_quotes_around_the_token_do_not_stop_injection(
        self, tmp_path
    ):
        marker = tmp_path / "dquoted"
        hostname = 'zz"; touch {}; "'.format(shlex.quote(_path(marker)))
        config = 'Match exec "true \\"%h\\""\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_negated_exec_still_must_not_run_the_hostname(self, tmp_path):
        marker = tmp_path / "negated"
        hostname = _payloads(marker)["substitution"]
        config = 'Match !exec "true %h"\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_final_pass_must_not_run_the_hostname(self, tmp_path):
        marker = tmp_path / "final"
        hostname = _payloads(marker)["semicolon"]
        config = 'Match final exec "true %n"\n    User matched\n'
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_canonical_pass_must_not_run_the_hostname(
        self, tmp_path, offline_names
    ):
        marker = tmp_path / "canonical"
        hostname = _payloads(marker)["semicolon"]
        config = (
            "CanonicalizeHostname yes\n"
            "CanonicalDomains example.test\n"
            'Match canonical exec "true %n"\n'
            "    User matched\n"
        )
        _lookup(config, hostname)
        _assert_absent(marker)

    def test_lookup_ssh_host_config_uses_the_same_expansion(self, tmp_path):
        marker = tmp_path / "wrapper"
        hostname = _payloads(marker)["semicolon"]
        config = SSHConfig.from_text(
            'Match exec "true %h"\n    User matched\n'
        )
        try:
            lookup_ssh_host_config(hostname, config)
        except Exception:
            pass
        _assert_absent(marker)


class TestProxyCommandHostnameInjection:
    def test_benign_hostname_still_runs_the_proxy_command(self, tmp_path):
        marker = tmp_path / "proxy-expected"
        config = 'Host *\n    ProxyCommand bash -c "touch {}" %h\n'.format(
            _path(marker)
        )
        options = SSHConfig.from_text(config).lookup("good-host")
        _run_proxy(options["proxycommand"])
        assert marker.is_file()

    def test_shell_proxy_command_does_not_run_the_hostname(self, tmp_path):
        marker = tmp_path / "proxy-shell"
        hostname = _payloads(marker)["semicolon"]
        config = 'Host *\n    ProxyCommand bash -c "true %h"\n'
        try:
            options = SSHConfig.from_text(config).lookup(hostname)
            _run_proxy(options["proxycommand"])
        except Exception:
            pass
        _assert_absent(marker)

    def test_shell_proxy_command_quote_break(self, tmp_path):
        marker = tmp_path / "proxy-break"
        hostname = "zz'; touch {}; '".format(shlex.quote(_path(marker)))
        config = "Host *\n    ProxyCommand bash -c \"true '%h'\"\n"
        try:
            options = SSHConfig.from_text(config).lookup(hostname)
            _run_proxy(options["proxycommand"])
        except Exception:
            pass
        _assert_absent(marker)
