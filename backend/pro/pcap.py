"""Dependency-free PCAP/PCAPNG flow feature extractor.

The generated schema is explicitly versioned and is not claimed to be identical
to the DoHMeter paper schema. No packet payload bytes are retained.
"""
from __future__ import print_function
import collections
import math
import socket
import statistics
import struct

SCHEMA = "doh-sentinel-pcap-flow-v1"
FLOW_IDLE_SECONDS = 120.0
FEATURES = [
    "duration_seconds", "packets_forward", "packets_reverse", "bytes_forward", "bytes_reverse",
    "packet_length_min", "packet_length_max", "packet_length_mean",
    "packet_length_median", "packet_length_stdev", "packet_length_variance",
    "packet_iat_mean_seconds", "packet_iat_median_seconds",
    "packet_iat_stdev_seconds", "response_time_seconds",
]


def _ipv4(raw):
    return socket.inet_ntop(socket.AF_INET, raw)


def _ipv6(raw):
    return socket.inet_ntop(socket.AF_INET6, raw)


def _transport(payload, proto, include_tcp_flags=False):
    if proto == 6 and len(payload) >= 20:
        off = (payload[12] >> 4) * 4
        if off < 20 or off > len(payload):
            return None
        result = struct.unpack("!HH", payload[:4]) + (payload[off:],)
        return result + (payload[13],) if include_tcp_flags else result
    if proto == 17 and len(payload) >= 8:
        result = struct.unpack("!HH", payload[:4]) + (payload[8:],)
        return result + (0,) if include_tcp_flags else result
    return None


def _decode_packet(data, linktype, include_tcp_flags=False):
    if linktype in (0, 108):  # BSD NULL / LOOP loopback captures
        if len(data) < 5:
            return None
        families = {struct.unpack("=I", data[:4])[0], struct.unpack("!I", data[:4])[0]}
        if 2 in families:
            return _decode_ipv4(data[4:], include_tcp_flags)
        if families.intersection((10, 23, 24, 28, 30)):
            return _decode_ipv6_packet(data[4:], include_tcp_flags)
        return None
    if linktype == 1:  # Ethernet
        if len(data) < 14:
            return None
        ethertype = struct.unpack("!H", data[12:14])[0]
        pos = 14
        while ethertype in (0x8100, 0x88a8, 0x9100):
            if len(data) < pos + 4:
                return None
            ethertype = struct.unpack("!H", data[pos + 2:pos + 4])[0]
            pos += 4
        if ethertype == 0x0800:
            return _decode_ipv4(data[pos:], include_tcp_flags)
        if ethertype == 0x86dd:
            return _decode_ipv6_packet(data[pos:], include_tcp_flags)
        return None
    if linktype == 101:  # raw IP
        if not data:
            return None
        version = data[0] >> 4
        return _decode_ipv4(data, include_tcp_flags) if version == 4 else _decode_ipv6_packet(data, include_tcp_flags) if version == 6 else None
    if linktype == 113:  # Linux cooked capture v1
        if len(data) < 16:
            return None
        typ = struct.unpack("!H", data[14:16])[0]
        return _decode_ipv4(data[16:], include_tcp_flags) if typ == 0x0800 else _decode_ipv6_packet(data[16:], include_tcp_flags) if typ == 0x86dd else None
    if linktype == 276:  # Linux cooked capture v2
        if len(data) < 20:
            return None
        typ = struct.unpack("!H", data[:2])[0]
        return _decode_ipv4(data[20:], include_tcp_flags) if typ == 0x0800 else _decode_ipv6_packet(data[20:], include_tcp_flags) if typ == 0x86dd else None
    return None


def _decode_ipv4(data, include_tcp_flags=False):
    if len(data) < 20 or data[0] >> 4 != 4:
        return None
    ihl = (data[0] & 15) * 4
    if ihl < 20 or len(data) < ihl:
        return None
    frag = struct.unpack("!H", data[6:8])[0]
    if frag & 0x1fff:  # Non-initial fragments have no transport header.
        return None
    proto = data[9]
    tr = _transport(data[ihl:], proto, include_tcp_flags)
    if tr is None:
        return None
    decoded = (_ipv4(data[12:16]), _ipv4(data[16:20]), proto, tr[0], tr[1], len(data), tr[2])
    return decoded + (tr[3],) if include_tcp_flags else decoded


def _decode_ipv6_packet(data, include_tcp_flags=False):
    if len(data) < 40 or data[0] >> 4 != 6:
        return None
    proto = data[6]
    pos = 40
    # Walk common IPv6 extension headers, bounded to avoid malformed chains.
    for _ in range(8):
        if proto in (0, 43, 60):
            if len(data) < pos + 2:
                return None
            nxt, size = data[pos], (data[pos + 1] + 1) * 8
        elif proto == 44:
            if len(data) < pos + 8:
                return None
            nxt, size = data[pos], 8
            if struct.unpack("!H", data[pos + 2:pos + 4])[0] & 0xfff8:
                return None
        elif proto == 51:
            if len(data) < pos + 2:
                return None
            nxt, size = data[pos], (data[pos + 1] + 2) * 4
        else:
            break
        if size <= 0 or len(data) < pos + size:
            return None
        proto, pos = nxt, pos + size
    tr = _transport(data[pos:], proto, include_tcp_flags)
    if tr is None:
        return None
    decoded = (_ipv6(data[8:24]), _ipv6(data[24:40]), proto, tr[0], tr[1], len(data), tr[2])
    return decoded + (tr[3],) if include_tcp_flags else decoded


def _classic_packets(blob):
    if len(blob) < 24:
        raise ValueError("Truncated PCAP global header")
    magic = blob[:4]
    formats = {
        b"\xd4\xc3\xb2\xa1": ("<", 1e6), b"\xa1\xb2\xc3\xd4": (">", 1e6),
        b"\x4d\x3c\xb2\xa1": ("<", 1e9), b"\xa1\xb2\x3c\x4d": (">", 1e9),
    }
    if magic not in formats:
        raise ValueError("Unsupported PCAP magic/version")
    endian, resolution = formats[magic]
    linktype = struct.unpack(endian + "I", blob[20:24])[0]
    pos, index = 24, 0
    while pos + 16 <= len(blob):
        sec, frac, incl, _orig = struct.unpack(endian + "IIII", blob[pos:pos + 16])
        pos += 16
        if incl > 64 * 1024 * 1024 or pos + incl > len(blob):
            raise ValueError("Invalid/truncated PCAP packet record")
        yield (sec + frac / resolution, blob[pos:pos + incl], linktype, index)
        pos += incl
        index += 1
    if pos != len(blob):
        raise ValueError("Trailing bytes in PCAP")


def _pcapng_packets(blob):
    pos, endian, linktypes, resolutions, index = 0, None, [], [], 0
    while pos + 12 <= len(blob):
        block_type_raw = blob[pos:pos + 4]
        if block_type_raw == b"\x0a\x0d\x0d\x0a":
            if pos + 12 > len(blob):
                raise ValueError("Truncated PCAPNG section header")
            marker = blob[pos + 8:pos + 12]
            if marker == b"\x4d\x3c\x2b\x1a": endian = "<"
            elif marker == b"\x1a\x2b\x3c\x4d": endian = ">"
            else: raise ValueError("Invalid PCAPNG byte-order magic")
            linktypes, resolutions = [], []
        if endian is None:
            raise ValueError("PCAPNG must start with a section header")
        block_type, length = struct.unpack(endian + "II", blob[pos:pos + 8])
        if length < 12 or length > 128 * 1024 * 1024 or pos + length > len(blob):
            raise ValueError("Invalid/truncated PCAPNG block")
        block = blob[pos + 8:pos + length - 4]
        if block_type == 1 and len(block) >= 8:  # Interface Description Block
            linktypes.append(struct.unpack(endian + "H", block[:2])[0]); resolutions.append(1e6)
            opt = 8
            while opt + 4 <= len(block):
                code, size = struct.unpack(endian + "HH", block[opt:opt + 4]); opt += 4
                if code == 0: break
                value = block[opt:opt + size]
                if code == 9 and value:
                    v = value[0]
                    resolutions[-1] = float(2 ** (v & 127) if v & 128 else 10 ** v)
                opt += (size + 3) & ~3
        elif block_type == 6 and len(block) >= 20:  # Enhanced Packet Block
            iid, high, low, caplen, _orig = struct.unpack(endian + "IIIII", block[:20])
            if iid >= len(linktypes) or caplen > 64 * 1024 * 1024 or 20 + caplen > len(block):
                raise ValueError("Invalid PCAPNG enhanced packet block")
            ts = ((high << 32) | low) / resolutions[iid]
            yield (ts, block[20:20 + caplen], linktypes[iid], index); index += 1
        elif block_type == 3 and len(block) >= 4 and linktypes:  # Simple Packet Block
            orig = struct.unpack(endian + "I", block[:4])[0]
            caplen = min(orig, len(block) - 4)
            # Simple Packet Blocks carry no timestamp; do not invent one.
            yield (None, block[4:4 + caplen], linktypes[0], index); index += 1
        pos += length
    if pos != len(blob):
        raise ValueError("Trailing bytes in PCAPNG")


def _stats(values):
    if not values:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    return (float(min(values)), float(max(values)), float(statistics.mean(values)),
            float(statistics.median(values)), float(statistics.pstdev(values)),
            float(statistics.pvariance(values)))


def analyze_bytes(blob, max_packets=2000000):
    """Parse a bounded capture into bidirectional TCP/UDP flows.

    This transport-flow schema is standalone: it cannot be fed into the legacy
    DoHLyzer checkpoints without a compatible, evaluated model.
    """
    if len(blob) < 4:
        raise ValueError("Capture is empty or too small")
    iterator = _pcapng_packets(blob) if blob[:4] == b"\x0a\x0d\x0d\x0a" else _classic_packets(blob)
    flows = collections.OrderedDict(); active = {}; generations = {}; packets = unsupported = 0
    for ts, raw, linktype, pidx in iterator:
        packets += 1
        if packets > max_packets:
            raise ValueError("Capture exceeds packet limit; split the file into smaller parts")
        p = _decode_packet(raw, linktype)
        if p is None:
            unsupported += 1; continue
        src, dst, proto, sport, dport, plen, payload = p
        a, b = (src, sport), (dst, dport)
        if (a, b) <= (b, a):
            base_key, forward = (src, sport, dst, dport, proto), True
        else:
            base_key, forward = (dst, dport, src, sport, proto), False
        prior_key = active.get(base_key)
        if prior_key is not None and ts is not None:
            prior_last = flows[prior_key]["last"]
            if prior_last is not None and ts - prior_last > FLOW_IDLE_SECONDS:
                generations[base_key] = generations.get(base_key, 0) + 1
                prior_key = None
        if prior_key is None:
            generation = generations.get(base_key, 0)
            key = base_key + (generation,)
            active[base_key] = key
        else:
            key = prior_key
        entry = flows.setdefault(key, {"timestamps": [], "lengths": [], "f": [], "r": [], "first_f": None, "first_r": None, "last": ts, "initiator": a})
        if len(flows) > 100000:
            raise ValueError("Capture exceeds 100,000 flow limit; split the file into smaller parts")
        forward = a == entry["initiator"]
        entry["lengths"].append(plen)
        if ts is not None:
            entry["timestamps"].append(ts)
            if entry["last"] is None or ts > entry["last"]: entry["last"] = ts
        direction = "f" if forward else "r"
        entry[direction].append((ts, plen, len(payload)))
        if ts is not None and forward and entry["first_f"] is None: entry["first_f"] = ts
        if ts is not None and not forward and entry["first_r"] is None: entry["first_r"] = ts
    result = []
    for key, e in flows.items():
        left, left_port, right, right_port, proto, _generation = key
        if e["initiator"] == (left, left_port):
            src, sport, dst, dport = left, left_port, right, right_port
        else:
            src, sport, dst, dport = right, right_port, left, left_port
        lengths = e["lengths"]; lens = _stats(lengths)
        times = sorted(e["timestamps"])
        iats = [max(0., times[i] - times[i - 1]) for i in range(1, len(times))]
        iat = _stats(iats)
        fbytes = sum(p[1] for p in e["f"]); rbytes = sum(p[1] for p in e["r"])
        duration = max(0., e["last"] - times[0]) if times and e["last"] is not None else None
        response = None
        if e["first_f"] is not None and e["first_r"] is not None:
            response = abs(e["first_r"] - e["first_f"])
        result.append({
            "source_ip": src, "destination_ip": dst, "source_port": sport,
            "destination_port": dport, "protocol": "TCP" if proto == 6 else "UDP",
            "duration_seconds": duration, "packets_forward": len(e["f"]),
            "packets_reverse": len(e["r"]), "bytes_forward": fbytes,
            "bytes_reverse": rbytes, "packet_length_min": lens[0],
            "packet_length_max": lens[1], "packet_length_mean": lens[2],
            "packet_length_median": lens[3], "packet_length_stdev": lens[4],
            "packet_length_variance": lens[5], "packet_iat_mean_seconds": iat[2] if len(times)>1 else None,
            "packet_iat_median_seconds": iat[3] if len(times)>1 else None, "packet_iat_stdev_seconds": iat[4] if len(times)>1 else None,
            "response_time_seconds": response,
            "timestamp_available": len(times) == len(e["lengths"]),
            "encrypted_dns_candidate": bool((sport == 443 or dport == 443) and proto in (6, 17)),
        })
    return {"schema": SCHEMA, "features": FEATURES, "packets_seen": packets,
            "unsupported_packets": unsupported, "flows": result,
            "flow_count": len(result), "doh_candidate_count": sum(x["encrypted_dns_candidate"] for x in result),
            "classification_status": "not_run_no_compatible_pcap_model",
            "notice": "Port 443 is only an encrypted-web candidate signal; it does not prove DNS-over-HTTPS. 5-tuples are split after 120 seconds idle; FIN/RST-based closure is not implemented."}
