"""Rate-limit identity: the real customer, and not spoofable by the client.

Run from orderbot-backend/:  python -m unittest discover tests
"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.client_ip import client_ip  # noqa: E402


def req(xff=None, peer="10.0.0.1"):
    headers = {"x-forwarded-for": xff} if xff is not None else {}
    return SimpleNamespace(headers=headers, client=SimpleNamespace(host=peer))


class ClientIp(unittest.TestCase):
    def tearDown(self):
        os.environ.pop("TRUSTED_PROXY_HOPS", None)

    def test_uses_address_added_by_our_proxy(self):
        self.assertEqual(client_ip(req("102.89.1.7")), "102.89.1.7")

    def test_client_supplied_prefix_is_ignored(self):
        # The attacker writes the left side; Render appends the real address.
        for fake in ("1.1.1.1", "9.9.9.9, 8.8.8.8", "spoof"):
            with self.subTest(fake=fake):
                self.assertEqual(client_ip(req(f"{fake}, 102.89.1.7")), "102.89.1.7")

    def test_two_proxy_hops(self):
        os.environ["TRUSTED_PROXY_HOPS"] = "2"
        # client -> CDN (appends client) -> load balancer (appends CDN)
        self.assertEqual(client_ip(req("6.6.6.6, 102.89.1.7, 172.64.0.9")), "102.89.1.7")

    def test_no_header_falls_back_to_socket_peer(self):
        self.assertEqual(client_ip(req()), "10.0.0.1")

    def test_zero_hops_trusts_no_header(self):
        os.environ["TRUSTED_PROXY_HOPS"] = "0"
        self.assertEqual(client_ip(req("6.6.6.6")), "10.0.0.1")

    def test_bad_setting_defaults_to_one_hop(self):
        os.environ["TRUSTED_PROXY_HOPS"] = "lots"
        self.assertEqual(client_ip(req("6.6.6.6, 102.89.1.7")), "102.89.1.7")


if __name__ == "__main__":
    unittest.main()
