"""Small, opt-in Npcap live capture adapter for localhost-bound DoH Sentinel.

Captures are synchronous, bounded, non-promiscuous, and never written to disk.
The caller must obtain an explicit UI consent checkbox for each capture.
"""
from __future__ import print_function
import ctypes
import pathlib
import struct
import sys
import time
import math
import collections
import json
import subprocess

MAX_DURATION_SECONDS = 300
MAX_PACKETS = 20000
MAX_CAPTURE_BYTES = 16 * 1024 * 1024
SNAPLEN = 8192
FILTER = b"tcp port 443 or udp port 443"
PROGRESS_INTERVAL_SECONDS = 1.0
STREAM_MAX_DURATION_SECONDS = 3600
STREAM_MAX_PACKETS = 1000000
STREAM_MAX_CAPTURE_BYTES = 1024 * 1024 * 1024
STREAM_MAX_ACTIVE_FLOWS = 4096
STREAM_MAX_PACKET_OBSERVATIONS = 200000
STREAM_MAX_BATCH_FLOWS = 64
STREAM_FILTER = b"tcp or udp"
STREAM_IDLE_SECONDS = 40.0
STREAM_MAX_FLOW_SECONDS = 90.0

from .pcap import _decode_packet
from .dohmeter_pcap import _feature_vector


class PcapIf(ctypes.Structure):
    pass
PcapIf._fields_ = [("next", ctypes.POINTER(PcapIf)), ("name", ctypes.c_char_p),
                   ("description", ctypes.c_char_p), ("addresses", ctypes.c_void_p),
                   ("flags", ctypes.c_uint)]


class TimeVal(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]


class PcapPkthdr(ctypes.Structure):
    _fields_ = [("ts", TimeVal), ("caplen", ctypes.c_uint32), ("len", ctypes.c_uint32)]


class BpfProgram(ctypes.Structure):
    _fields_ = [("bf_len", ctypes.c_uint), ("bf_insns", ctypes.c_void_p)]


def _load():
    if sys.platform != "win32":
        raise RuntimeError("Live capture is currently supported only on Windows with Npcap")
    candidates = [pathlib.Path(r"C:\Windows\System32\Npcap\wpcap.dll"),
                  pathlib.Path(r"C:\Windows\System32\wpcap.dll")]
    dll = next((x for x in candidates if x.is_file()), None)
    if dll is None:
        raise RuntimeError("Npcap wpcap.dll was not found")
    lib = ctypes.WinDLL(str(dll))
    lib.pcap_findalldevs.argtypes = [ctypes.POINTER(ctypes.POINTER(PcapIf)), ctypes.c_char_p]
    lib.pcap_findalldevs.restype = ctypes.c_int
    lib.pcap_freealldevs.argtypes = [ctypes.POINTER(PcapIf)]
    lib.pcap_open_live.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p]
    lib.pcap_open_live.restype = ctypes.c_void_p
    lib.pcap_close.argtypes = [ctypes.c_void_p]
    lib.pcap_datalink.argtypes = [ctypes.c_void_p]
    lib.pcap_datalink.restype = ctypes.c_int
    lib.pcap_compile.argtypes = [ctypes.c_void_p, ctypes.POINTER(BpfProgram), ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
    lib.pcap_compile.restype = ctypes.c_int
    lib.pcap_setfilter.argtypes = [ctypes.c_void_p, ctypes.POINTER(BpfProgram)]
    lib.pcap_setfilter.restype = ctypes.c_int
    lib.pcap_freecode.argtypes = [ctypes.POINTER(BpfProgram)]
    lib.pcap_next_ex.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.POINTER(PcapPkthdr)), ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))]
    lib.pcap_next_ex.restype = ctypes.c_int
    lib.pcap_geterr.argtypes = [ctypes.c_void_p]
    lib.pcap_geterr.restype = ctypes.c_char_p
    return lib


def interfaces():
    lib = _load()
    head = ctypes.POINTER(PcapIf)()
    err = ctypes.create_string_buffer(256)
    rc = lib.pcap_findalldevs(ctypes.byref(head), err)
    if rc != 0:
        raise RuntimeError("Npcap interface enumeration failed: " + err.value.decode("utf-8", "replace"))
    result = []
    try:
        node = head
        while node:
            item = node.contents
            name = item.name.decode("utf-8", "replace") if item.name else ""
            description = item.description.decode("utf-8", "replace") if item.description else name
            if name:
                result.append({"name": name, "description": description,
                               "loopback": "loopback" in description.lower() or "loopback" in name.lower(),
                               "windows_name": None, "is_up": None, "recommended": False})
            node = item.next
    finally:
        if head:
            lib.pcap_freealldevs(head)
    if sys.platform == "win32" and result:
        try:
            script = ("$a=Get-NetAdapter -IncludeHidden -ErrorAction SilentlyContinue | "
                      "Select-Object InterfaceGuid,Name,ifIndex,Status,HardwareInterface; "
                      "$r=Get-NetRoute -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue | "
                      "Sort-Object RouteMetric | Select-Object -First 1 -ExpandProperty InterfaceIndex; "
                      "@{adapters=@($a);default_ifindex=$r} | ConvertTo-Json -Depth 4 -Compress")
            completed = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive",
                                        "-Command", script], stdout=subprocess.PIPE,
                                       stderr=subprocess.DEVNULL, timeout=3,
                                       universal_newlines=True)
            inventory = json.loads(completed.stdout) if completed.returncode == 0 and completed.stdout.strip() else {}
            adapters = inventory.get("adapters", [])
            if isinstance(adapters, dict):
                adapters = [adapters]
            by_guid = {}
            for adapter in adapters:
                guid = str(adapter.get("InterfaceGuid") or "").strip("{}").lower()
                if guid:
                    by_guid[guid] = adapter
            default_index = str(inventory.get("default_ifindex") or "")
            for item in result:
                name_lower = item["name"].lower()
                match = next((adapter for guid, adapter in by_guid.items() if guid in name_lower), None)
                if match:
                    item["windows_name"] = match.get("Name")
                    item["is_up"] = str(match.get("Status", "")).lower() == "up"
                    item["recommended"] = item["is_up"] and (
                        not default_index or str(match.get("ifIndex", "")) == default_index)
                    if item["windows_name"]:
                        item["description"] = str(item["windows_name"]) + " · " + description
        except (OSError, subprocess.SubprocessError, ValueError, TypeError):
            pass
    return result


def capture(device, duration_seconds, consent, stop_event=None, progress_callback=None):
    if consent is not True:
        raise ValueError("Explicit per-capture consent is required")
    duration = float(duration_seconds)
    if duration < 1 or duration > MAX_DURATION_SECONDS:
        raise ValueError("Capture duration must be between 1 and %d seconds" % MAX_DURATION_SECONDS)
    allowed = {x["name"] for x in interfaces()}
    if device not in allowed:
        raise ValueError("Select an interface returned by the local interface list")
    lib = _load()
    err = ctypes.create_string_buffer(256)
    handle = lib.pcap_open_live(device.encode("utf-8"), SNAPLEN, 0, 250, err)
    if not handle:
        raise RuntimeError("Npcap could not open the selected interface: " + err.value.decode("utf-8", "replace"))
    packets, total_bytes = 0, 0
    blob = bytearray()
    linktype = None
    stopped_by_user = False
    try:
        linktype = int(lib.pcap_datalink(handle))
        program = BpfProgram()
        if lib.pcap_compile(handle, ctypes.byref(program), FILTER, 1, 0xffffffff) != 0:
            raise RuntimeError("Could not compile the bounded DoH-candidate capture filter")
        try:
            if lib.pcap_setfilter(handle, ctypes.byref(program)) != 0:
                raise RuntimeError("Could not apply the bounded DoH-candidate capture filter")
        finally:
            lib.pcap_freecode(ctypes.byref(program))
        # Classic PCAP little-endian global header. Packet bodies exist in memory only.
        blob.extend(struct.pack("<IHHIIII", 0xa1b2c3d4, 2, 4, 0, 0, SNAPLEN, linktype))
        stop_at = time.monotonic() + duration
        next_progress = time.monotonic()
        header = ctypes.POINTER(PcapPkthdr)()
        data = ctypes.POINTER(ctypes.c_ubyte)()
        while time.monotonic() < stop_at:
            if stop_event is not None and stop_event.is_set():
                stopped_by_user = True
                break
            now = time.monotonic()
            if progress_callback is not None and now >= next_progress:
                progress_callback({"elapsed_seconds": min(duration, duration - max(0.0, stop_at - now)),
                                   "packets_captured": packets, "captured_frame_bytes": total_bytes,
                                   "capture_rate_packets_per_second": packets / max(now - (stop_at - duration), 1e-9),
                                   "limits": {"max_duration_seconds": MAX_DURATION_SECONDS,
                                              "max_packets": MAX_PACKETS,
                                              "max_capture_bytes": MAX_CAPTURE_BYTES,
                                              "snaplen_bytes": SNAPLEN}})
                next_progress = now + PROGRESS_INTERVAL_SECONDS
            rc = lib.pcap_next_ex(handle, ctypes.byref(header), ctypes.byref(data))
            if rc == 0:
                continue
            if rc == -2:
                break
            if rc == -1:
                raise RuntimeError("Npcap read failed: " + (lib.pcap_geterr(handle) or b"unknown error").decode("utf-8", "replace"))
            if rc != 1 or not header or not data:
                continue
            h = header.contents
            caplen = int(h.caplen)
            if caplen > SNAPLEN or packets >= MAX_PACKETS or total_bytes + caplen > MAX_CAPTURE_BYTES:
                break
            frame = ctypes.string_at(data, caplen)
            blob.extend(struct.pack("<IIII", int(h.ts.tv_sec), int(h.ts.tv_usec), caplen, int(h.len)))
            blob.extend(frame)
            packets += 1
            total_bytes += caplen
    finally:
        lib.pcap_close(handle)
    actual_elapsed = min(duration, max(0.0, time.monotonic() - (stop_at - duration)))
    return {"pcap_bytes": bytes(blob), "packets_captured": packets,
            "captured_frame_bytes": total_bytes, "linktype": linktype,
            "duration_seconds": actual_elapsed, "requested_duration_seconds": duration,
            "filter": FILTER.decode("ascii"),
            "promiscuous": False, "raw_capture_persisted": False,
            "stopped_by_user": stopped_by_user,
            "capture_limits": {"max_duration_seconds": MAX_DURATION_SECONDS,
                               "max_packets": MAX_PACKETS, "max_capture_bytes": MAX_CAPTURE_BYTES,
                               "snaplen_bytes": SNAPLEN}}


class LiveFlowManager(object):
    """Bounded aggregate-only flow state; packet payloads are never retained."""
    def __init__(self, max_flows=STREAM_MAX_ACTIVE_FLOWS,
                 max_observations=STREAM_MAX_PACKET_OBSERVATIONS):
        self.max_flows = int(max_flows)
        self.max_observations = int(max_observations)
        self.active = {}
        self.sequence = 0
        self.observations = 0
        self.evicted_flows = 0
        self.incomplete_flows = 0

    @staticmethod
    def _base(src, sport, dst, dport, proto):
        a, b = (src, int(sport)), (dst, int(dport))
        if a <= b:
            return (a, b, int(proto)), True
        return (b, a, int(proto)), False

    def _finish(self, key, reason, complete):
        entry = self.active.pop(key)
        self.observations -= len(entry["packets"])
        packets = entry["packets"]
        src, sport = entry["initiator"]
        dst, dport = entry["peer"]
        features, duration, timestamped = _feature_vector({"packets": packets})
        packet_count = len(packets)
        directions = set(item[2] for item in packets)
        is_tcp = entry["proto"] == 6
        quality_reason = None
        eligible = bool(complete)
        if not timestamped:
            eligible, quality_reason = False, "timestamp_missing"
        elif packet_count < 4 or len(directions) < 2:
            eligible, quality_reason = False, "insufficient_bidirectional_packets"
        elif is_tcp and not entry["syn_seen"]:
            eligible, quality_reason = False, "tcp_handshake_not_observed"
        elif is_tcp and not (entry["reset_seen"] or len(entry["fin_directions"]) == 2):
            eligible, quality_reason = False, "tcp_connection_not_closed"
        elif not is_tcp:
            # The current CIRA model's live validity has not been verified on UDP/QUIC.
            eligible, quality_reason = False, "udp_quic_model_unverified"
        if not complete:
            eligible = False
        if not eligible:
            self.incomplete_flows += 1
        self.sequence += 1
        return {
            "flow_sequence": self.sequence,
            "source_ip": src, "source_port": sport, "destination_ip": dst,
            "destination_port": dport, "protocol": "TCP" if is_tcp else "UDP",
            "first_timestamp": entry["first_timestamp"],
            "last_timestamp": entry["last_timestamp"],
            "duration_seconds": duration, "packet_count": packet_count,
            "packets_forward": sum(1 for item in packets if item[2]),
            "packets_reverse": sum(1 for item in packets if not item[2]),
            "complete": bool(complete), "model_eligible": bool(eligible),
            "quality_reason": quality_reason, "completion_reason": reason,
            "encrypted_dns_candidate": bool((sport == 443 or dport == 443) and is_tcp),
            "features": features,
        }

    def expire(self, now_mono, force_reason=None):
        finished = []
        for key, entry in list(self.active.items()):
            idle = max(0.0, float(now_mono) - entry["last_mono"])
            age = max(0.0, float(now_mono) - entry["first_mono"])
            if force_reason:
                finished.append(self._finish(key, force_reason, False))
            elif age >= STREAM_MAX_FLOW_SECONDS:
                finished.append(self._finish(key, "flow_duration_limit", False))
            elif idle >= STREAM_IDLE_SECONDS:
                finished.append(self._finish(key, "idle_timeout", True))
        return finished

    def feed(self, timestamp, frame_length, decoded, now_mono=None):
        now_mono = time.monotonic() if now_mono is None else float(now_mono)
        src, dst, proto, sport, dport = decoded[:5]
        flags = int(decoded[7]) if len(decoded) > 7 else 0
        key, forward = self._base(src, sport, dst, dport, proto)
        entry = self.active.get(key)
        completed = []
        if entry is not None and now_mono - entry["last_mono"] >= STREAM_IDLE_SECONDS:
            completed.append(self._finish(key, "idle_timeout", True))
            entry = None
        if entry is not None and now_mono - entry["first_mono"] >= STREAM_MAX_FLOW_SECONDS:
            completed.append(self._finish(key, "flow_duration_limit", False))
            entry = None
        if entry is None:
            if len(self.active) >= self.max_flows:
                oldest = min(self.active, key=lambda item: self.active[item]["last_mono"])
                completed.append(self._finish(oldest, "active_flow_limit", False))
                self.evicted_flows += 1
            self.sequence += 1
            entry = {
                "flow_id": self.sequence, "initiator": (src, int(sport)),
                "peer": (dst, int(dport)), "proto": int(proto),
                "first_timestamp": float(timestamp), "last_timestamp": float(timestamp),
                "first_mono": now_mono, "last_mono": now_mono,
                "packets": [], "fin_directions": set(), "syn_seen": False,
                "reset_seen": False,
            }
            self.active[key] = entry
        if self.observations >= self.max_observations:
            return completed, "packet_observation_memory_limit"
        forward = (src, int(sport)) == entry["initiator"]
        entry["packets"].append((float(timestamp), int(frame_length), forward))
        self.observations += 1
        entry["last_timestamp"] = float(timestamp)
        entry["last_mono"] = now_mono
        if proto == 6:
            entry["syn_seen"] = entry["syn_seen"] or bool(flags & 0x02 and not flags & 0x10 and forward)
            if flags & 0x04:
                entry["reset_seen"] = True
            if flags & 0x01:
                entry["fin_directions"].add(forward)
            if entry["reset_seen"] or len(entry["fin_directions"]) == 2:
                completed.append(self._finish(key, "tcp_reset" if entry["reset_seen"] else "tcp_close", True))
        return completed, None

    def stats(self):
        return {"active_flows": len(self.active), "buffered_packet_observations": self.observations,
                "evicted_flows": self.evicted_flows, "incomplete_flows": self.incomplete_flows}


def capture_continuous(device, max_duration_seconds=STREAM_MAX_DURATION_SECONDS,
                       consent=False, stop_event=None, progress_callback=None,
                       flow_callback=None):
    """Read authorized TCP/UDP traffic until stopped or a safety limit is hit.

    Raw packet bytes are inspected synchronously then discarded. Only timestamps,
    frame lengths, direction bits and derived features remain in bounded memory.
    """
    if consent is not True:
        raise ValueError("Explicit per-session consent is required")
    duration_limit = float(max_duration_seconds)
    if duration_limit < 1 or duration_limit > STREAM_MAX_DURATION_SECONDS:
        raise ValueError("Session safety duration must be between 1 and %d seconds" % STREAM_MAX_DURATION_SECONDS)
    allowed = {item["name"] for item in interfaces()}
    if device not in allowed:
        raise ValueError("Select an interface returned by the local interface list")
    lib = _load()
    err = ctypes.create_string_buffer(256)
    handle = lib.pcap_open_live(device.encode("utf-8"), SNAPLEN, 0, 250, err)
    if not handle:
        raise RuntimeError("Npcap could not open the selected interface: " + err.value.decode("utf-8", "replace"))
    linktype = int(lib.pcap_datalink(handle))
    manager = LiveFlowManager()
    packets = packet_bytes = unsupported = 0
    started = time.monotonic()
    next_update = started
    pending = []
    stop_reason = "stopped_by_user"
    try:
        program = BpfProgram()
        if lib.pcap_compile(handle, ctypes.byref(program), STREAM_FILTER, 1, 0xffffffff) != 0:
            raise RuntimeError("Could not compile the TCP/UDP network capture filter")
        try:
            if lib.pcap_setfilter(handle, ctypes.byref(program)) != 0:
                raise RuntimeError("Could not apply the TCP/UDP network capture filter")
        finally:
            lib.pcap_freecode(ctypes.byref(program))
        header = ctypes.POINTER(PcapPkthdr)()
        data = ctypes.POINTER(ctypes.c_ubyte)()
        while True:
            now = time.monotonic()
            elapsed = now - started
            if stop_event is not None and stop_event.is_set():
                stop_reason = "stopped_by_user"
                break
            if elapsed >= duration_limit:
                stop_reason = "session_duration_safety_limit"
                break
            if packets >= STREAM_MAX_PACKETS:
                stop_reason = "packet_count_safety_limit"
                break
            if packet_bytes >= STREAM_MAX_CAPTURE_BYTES:
                stop_reason = "observed_bytes_safety_limit"
                break
            rc = lib.pcap_next_ex(handle, ctypes.byref(header), ctypes.byref(data))
            now = time.monotonic()
            if rc == 0:
                pending.extend(manager.expire(now))
            elif rc == -2:
                stop_reason = "capture_device_ended"
                break
            elif rc == -1:
                raise RuntimeError("Npcap read failed: " + (lib.pcap_geterr(handle) or b"unknown error").decode("utf-8", "replace"))
            elif rc == 1 and header and data:
                h = header.contents
                caplen = int(h.caplen)
                if caplen > SNAPLEN:
                    unsupported += 1
                else:
                    frame = ctypes.string_at(data, caplen)
                    decoded = _decode_packet(frame, linktype, include_tcp_flags=True)
                    packets += 1
                    packet_bytes += caplen
                    if decoded is None:
                        unsupported += 1
                    else:
                        done, resource_stop = manager.feed(
                            float(h.ts.tv_sec) + float(h.ts.tv_usec) / 1000000.0,
                            caplen, decoded, now_mono=now)
                        pending.extend(done)
                        if resource_stop:
                            stop_reason = resource_stop
                            break
                if "frame" in locals():
                    del frame
            if len(pending) >= STREAM_MAX_BATCH_FLOWS:
                if flow_callback is not None:
                    flow_callback(pending[:])
                pending.clear()
            if now >= next_update:
                pending.extend(manager.expire(now))
                if flow_callback is not None and pending:
                    flow_callback(pending[:])
                    pending.clear()
                elapsed = now - started
                if progress_callback is not None:
                    progress_callback({
                        "elapsed_seconds": elapsed, "packets_captured": packets,
                        "captured_frame_bytes": packet_bytes,
                        "capture_rate_packets_per_second": packets / max(elapsed, 1e-9),
                        "capture_rate_bytes_per_second": packet_bytes / max(elapsed, 1e-9),
                        "active_flows": len(manager.active), "completed_flows": manager.sequence,
                        "buffered_packet_observations": manager.observations,
                        "evicted_flows": manager.evicted_flows,
                        "incomplete_flows": manager.incomplete_flows,
                        "unsupported_packets": unsupported,
                        "limits": {"duration_seconds": int(duration_limit),
                                   "packets": STREAM_MAX_PACKETS,
                                   "observed_bytes": STREAM_MAX_CAPTURE_BYTES,
                                   "active_flows": STREAM_MAX_ACTIVE_FLOWS,
                                   "packet_observations": STREAM_MAX_PACKET_OBSERVATIONS},
                    })
                next_update = now + PROGRESS_INTERVAL_SECONDS
        pending.extend(manager.expire(time.monotonic(), force_reason=stop_reason))
        if flow_callback is not None and pending:
            flow_callback(pending[:])
            pending.clear()
    finally:
        lib.pcap_close(handle)
    elapsed = max(0.0, time.monotonic() - started)
    return {
        "interface": device, "linktype": linktype, "packets_captured": packets,
        "captured_frame_bytes": packet_bytes, "unsupported_packets": unsupported,
        "duration_seconds": elapsed, "capture_rate_packets_per_second": packets / max(elapsed, 1e-9),
        "capture_rate_bytes_per_second": packet_bytes / max(elapsed, 1e-9),
        "capture_filter": STREAM_FILTER.decode("ascii"), "promiscuous": False,
        "raw_capture_persisted": False, "stop_reason": stop_reason,
        "stopped_by_user": stop_reason == "stopped_by_user",
        "flow_state": manager.stats(),
        "resource_limits": {"duration_seconds": int(duration_limit),
                            "packets": STREAM_MAX_PACKETS,
                            "observed_bytes": STREAM_MAX_CAPTURE_BYTES,
                            "active_flows": STREAM_MAX_ACTIVE_FLOWS,
                            "packet_observations": STREAM_MAX_PACKET_OBSERVATIONS},
    }
