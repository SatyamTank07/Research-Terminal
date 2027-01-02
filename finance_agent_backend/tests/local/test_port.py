"""The local app keeps its port unless another program has it, however that program opened it."""

import socket
import unittest

from app.local.errors import LocalAppError
from app.local.port import PORTS_TO_TRY, is_free, pick_port


def _listen(case: unittest.TestCase, family: socket.AddressFamily, host: str, port: int = 0) -> int:
    taken = socket.socket(family, socket.SOCK_STREAM)
    case.addCleanup(taken.close)
    taken.bind((host, port))
    taken.listen()
    return taken.getsockname()[1]


class PortTests(unittest.TestCase):
    def test_a_free_port_is_kept(self):
        first = next(port for port in range(21000, 22000) if is_free(port))
        self.assertEqual(pick_port(first), first)

    def test_a_port_another_program_has_is_passed_over(self):
        for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::1")):
            with self.subTest(host):
                port = _listen(self, family, host)
                self.assertFalse(is_free(port))
                self.assertGreater(pick_port(port), port)

    def test_no_free_port_is_said_in_words(self):
        first = next(p for p in range(22000, 30000, PORTS_TO_TRY) if all(is_free(q) for q in range(p, p + PORTS_TO_TRY)))
        for port in range(first, first + PORTS_TO_TRY):
            _listen(self, socket.AF_INET, "127.0.0.1", port)
        with self.assertRaisesRegex(LocalAppError, "all in use"):
            pick_port(first)
