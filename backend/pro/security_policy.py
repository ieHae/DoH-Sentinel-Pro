"""Small, dependency-free guards for the local-only DoH Sentinel API."""
from __future__ import print_function

import ipaddress
from urllib.parse import urlsplit


def is_loopback_bind_host(host):
    """Return true only for localhost or a literal loopback IP address."""
    value = str(host or "").strip().lower()
    if value == "localhost":
        return True
    try:
        return ipaddress.ip_address(value.strip("[]")).is_loopback
    except ValueError:
        return False


def mutation_origin_allowed(host_header, origin, port):
    """Allow local clients but reject cross-site and DNS-rebinding hosts.

    Clients without an Origin header (for example, a local CLI) remain usable,
    but their Host header must still name one of the app's loopback endpoints.
    """
    host = str(host_header or "").strip().lower()
    port = int(port)
    allowed_hosts = {
        "127.0.0.1:%d" % port,
        "localhost:%d" % port,
        "[::1]:%d" % port,
    }
    if host not in allowed_hosts:
        return False
    if origin is None:
        return True
    try:
        parsed = urlsplit(str(origin))
        return (parsed.scheme.lower() == "http"
                and parsed.netloc.lower() == host
                and parsed.path == ""
                and not parsed.query
                and not parsed.fragment)
    except (TypeError, ValueError):
        return False


def request_body_status(content_length, maximum_bytes):
    """Return (allowed, reason) before a request body is parsed or buffered."""
    try:
        length = int(content_length)
    except (TypeError, ValueError):
        return False, "invalid_content_length"
    if length < 0:
        return False, "negative_content_length"
    if length > int(maximum_bytes):
        return False, "request_too_large"
    return True, None
