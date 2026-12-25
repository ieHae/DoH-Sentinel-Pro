from __future__ import print_function
import io
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

BACKEND = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))
from pro import fetch_external_hkd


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


class AcquisitionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old_out = fetch_external_hkd.OUT
        fetch_external_hkd.OUT = pathlib.Path(self.temp.name)
        self.spec = {"url": "https://eprints.lib.hokudai.ac.jp/test.csv",
                     "filename": "source/test.csv", "max_bytes": 4096, "format": "csv",
                     "handle": "https://hdl.handle.net/2115/test", "citation": "fixture"}

    def tearDown(self):
        fetch_external_hkd.OUT = self.old_out
        self.temp.cleanup()

    def test_existing_target_is_never_overwritten_by_default(self):
        target = fetch_external_hkd.OUT / self.spec["filename"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"user data")
        with self.assertRaises(FileExistsError):
            fetch_external_hkd.download("fixture", self.spec)
        self.assertEqual(target.read_bytes(), b"user data")

    def test_html_error_cleans_partial_file(self):
        fake = FakeResponse(b"<html>not the dataset</html>" + (b"x" * 256), self.spec["url"])
        with mock.patch.object(fetch_external_hkd.urllib.request, "urlopen", return_value=fake):
            with self.assertRaises(ValueError):
                fetch_external_hkd.download("fixture", self.spec)
        target = fetch_external_hkd.OUT / self.spec["filename"]
        self.assertFalse(target.exists())
        self.assertEqual(list(target.parent.glob(".hkd-download-*.part")), [])

    def test_cross_host_redirect_is_rejected(self):
        fake = FakeResponse(b"x" * 256, "https://attacker.invalid/file.csv")
        with mock.patch.object(fetch_external_hkd.urllib.request, "urlopen", return_value=fake):
            with self.assertRaises(ValueError):
                fetch_external_hkd.download("fixture", self.spec)
        target = fetch_external_hkd.OUT / self.spec["filename"]
        self.assertFalse(target.exists())
        self.assertEqual(list(target.parent.glob(".hkd-download-*.part")), [])


if __name__ == "__main__":
    unittest.main()
