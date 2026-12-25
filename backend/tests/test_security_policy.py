import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro.security_policy import is_loopback_bind_host, mutation_origin_allowed, request_body_status


class SecurityPolicyTests(unittest.TestCase):
    def test_loopback_bind_names_and_literals(self):
        for host in ("localhost", "127.0.0.1", "::1", "[::1]"):
            self.assertTrue(is_loopback_bind_host(host), host)

    def test_non_loopback_or_dns_names_are_not_bindable(self):
        for host in ("0.0.0.0", "192.168.1.10", "example.test", ""):
            self.assertFalse(is_loopback_bind_host(host), host)

    def test_same_origin_and_originless_loopback_api_calls_are_allowed(self):
        self.assertTrue(mutation_origin_allowed("127.0.0.1:8766", "http://127.0.0.1:8766", 8766))
        self.assertTrue(mutation_origin_allowed("localhost:8766", "http://localhost:8766", 8766))
        self.assertTrue(mutation_origin_allowed("127.0.0.1:8766", None, 8766))

    def test_cross_site_origin_is_rejected(self):
        self.assertFalse(mutation_origin_allowed("127.0.0.1:8766", "https://attacker.test", 8766))

    def test_dns_rebinding_host_is_rejected_even_if_origin_matches(self):
        self.assertFalse(mutation_origin_allowed("attacker.test:8766", "http://attacker.test:8766", 8766))

    def test_origin_with_path_or_non_http_scheme_is_rejected(self):
        self.assertFalse(mutation_origin_allowed("127.0.0.1:8766", "file://127.0.0.1:8766", 8766))
        self.assertFalse(mutation_origin_allowed("127.0.0.1:8766", "http://127.0.0.1:8766/path", 8766))

    def test_body_length_limit_is_checked_before_parsing(self):
        self.assertEqual(request_body_status("1024", 2048), (True, None))
        self.assertEqual(request_body_status("2049", 2048), (False, "request_too_large"))

    def test_malformed_and_negative_lengths_are_rejected(self):
        self.assertEqual(request_body_status("invalid", 2048), (False, "invalid_content_length"))
        self.assertEqual(request_body_status("-1", 2048), (False, "negative_content_length"))


if __name__ == "__main__":
    unittest.main()
