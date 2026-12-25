import io
import pathlib
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro import fetch_external_pcap


class FakeResponse(object):
    def __init__(self, payload, url):
        self.payload = io.BytesIO(payload)
        self.url = url

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.payload.close()

    def geturl(self):
        return self.url

    def read(self, size=-1):
        return self.payload.read(size)


def tar_gz(name="capture/sample.pcap", payload=b"synthetic fixture"):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        info = tarfile.TarInfo(name)
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    return output.getvalue()


class ExternalPcapAcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.old_root = fetch_external_pcap.ROOT
        fetch_external_pcap.ROOT = self.root
        self.spec = {
            "url": "https://github.com/example/archive.tar.gz",
            "filename": "test/archive.tar.gz",
            "max_bytes": 4096,
            "max_expanded_bytes": 1024,
            "max_members": 20,
            "dataset_id": "Test-PCAP-Source",
            "citation": "test fixture",
            "allowed_hosts": ["github.com", "release-assets.githubusercontent.com"],
        }

    def tearDown(self):
        fetch_external_pcap.ROOT = self.old_root
        self.temp.cleanup()

    def test_valid_archive_is_hashed_inspected_and_not_extracted(self):
        payload = tar_gz()
        response = FakeResponse(payload, "https://release-assets.githubusercontent.com/archive.tar.gz")
        with mock.patch.object(fetch_external_pcap, "open_source", return_value=response):
            record = fetch_external_pcap.download("fixture", self.spec, self.root)
        target = self.root / self.spec["filename"]
        self.assertTrue(target.is_file())
        self.assertEqual(record["bytes"], len(payload))
        self.assertEqual(record["archive_audit"]["pcap_member_count"], 1)
        self.assertFalse(record["archive_extracted"])
        self.assertFalse((self.root / "capture" / "sample.pcap").exists())

    def test_existing_target_is_preserved_without_replace(self):
        target = self.root / self.spec["filename"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"user data")
        with self.assertRaises(FileExistsError):
            fetch_external_pcap.download("fixture", self.spec, self.root)
        self.assertEqual(target.read_bytes(), b"user data")

    def test_untrusted_redirect_is_rejected_and_temp_file_removed(self):
        response = FakeResponse(tar_gz(), "https://attacker.invalid/archive.tar.gz")
        with mock.patch.object(fetch_external_pcap, "open_source", return_value=response):
            with self.assertRaises(ValueError):
                fetch_external_pcap.download("fixture", self.spec, self.root)
        self.assertFalse((self.root / self.spec["filename"]).exists())
        self.assertEqual(list((self.root / "test").glob(".pcap-download-*.part")), [])

    def test_non_archive_payload_is_rejected_and_temp_file_removed(self):
        response = FakeResponse(b"<html>not an archive</html>" + b"x" * 256, "https://github.com/example/archive.tar.gz")
        with mock.patch.object(fetch_external_pcap, "open_source", return_value=response):
            with self.assertRaises(ValueError):
                fetch_external_pcap.download("fixture", self.spec, self.root)
        self.assertFalse((self.root / self.spec["filename"]).exists())
        self.assertEqual(list((self.root / "test").glob(".pcap-download-*.part")), [])

    def test_tar_path_traversal_is_rejected_without_extraction(self):
        response = FakeResponse(tar_gz("../escape.pcap"), "https://github.com/example/archive.tar.gz")
        with mock.patch.object(fetch_external_pcap, "open_source", return_value=response):
            with self.assertRaises(ValueError):
                fetch_external_pcap.download("fixture", self.spec, self.root)
        self.assertFalse((self.root / "test" / "escape.pcap").exists())
        self.assertFalse((self.root / self.spec["filename"]).exists())

    def test_redirect_handler_blocks_unapproved_host_before_following(self):
        handler = fetch_external_pcap.AllowlistedRedirectHandler(self.spec["allowed_hosts"])
        request = urllib.request.Request(self.spec["url"])
        with self.assertRaises(ValueError):
            handler.redirect_request(request, None, 302, "Found", {}, "http://attacker.invalid/archive.tar.gz")


if __name__ == "__main__":
    unittest.main()
