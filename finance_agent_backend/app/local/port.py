"""Picks the port of the local app: always the same one, so it can be bookmarked, unless another program has it."""

import socket

from app.local.errors import LocalAppError

DEFAULT_PORT = 28417  # below the ports systems hand out by themselves, and not a usual one for other programs
PORTS_TO_TRY = 20
LOOPBACKS = ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1"))


def _answers(family: socket.AddressFamily, host: str, port: int) -> bool:
    try:
        with socket.socket(family, socket.SOCK_STREAM) as probe:
            probe.settimeout(0.5)
            return probe.connect_ex((host, port)) == 0
    except OSError:  # a computer without IPv6
        return False


def is_free(port: int) -> bool:
    """Nobody answers on it and it can be opened. Both checks: a program on `*:port` or on ::1 only does not stop us
    from opening 127.0.0.1, but a browser asking for localhost could then reach that program."""
    if any(_answers(family, host, port) for family, host in LOOPBACKS):
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def pick_port(first: int = DEFAULT_PORT) -> int:
    for port in range(first, first + PORTS_TO_TRY):
        if is_free(port):
            return port
    raise LocalAppError(f"Ports {first} to {first + PORTS_TO_TRY - 1} are all in use. Close a program and try again.")
