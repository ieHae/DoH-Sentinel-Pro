import io
import pathlib
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro import extract_external_pcap


def make_tar(path, members):
    with tarfile.open(str(path), "w:gz") as archive:
        for name, payload, kind in members:
            info = tarfile.TarInfo(name)
            if kind == "file":
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))
            elif kind == "symlink":
                info.type = tarfile.SYMTYPE
                info.linkname = payload.decode("utf-8")
                archive.addfile(info)


class ExternalPcapExtractorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.temp.name)
        self.old_root = extract_external_pcap.ROOT
        extract_external_pcap.ROOT = self.root
        self.archive = self.root / "capture.tar.gz"

    def tearDown(self):
        extract_external_pcap.ROOT = self.old_root
        self.temp.cleanup()

    def test_extracts_only_pcap_and_publishes_hash_manifest_atomically(self):
        make_tar(self.archive, [
            ("notes/readme.txt", b"metadata", "file"),
            ("capture/a.pcap", b"pcap bytes", "file"),
        ])
        output = self.root / "data" / "extracted"
        result = extract_external_pcap.extract_archive(self.archive, output, "fixture")
        self.assertEqual(len(result["pcap_files"]), 1)
        self.assertEqual((output / "capture" / "a.pcap").read_bytes(), b"pcap bytes")
        self.assertTrue((output / "EXTRACTION_MANIFEST.json").is_file())
        self.assertEqual(result["pcap_files"][0]["bytes"], 10)

    def test_rejects_existing_output_without_modifying_it(self):
        make_tar(self.archive, [("a.pcap", b"bytes", "file")])
        output = self.root / "existing"
        output.mkdir()
        sentinel = output / "sentinel.txt"
        sentinel.write_text("preserve", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            extract_external_pcap.extract_archive(self.archive, output, "fixture")
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "preserve")

    def test_rejects_traversal_and_leaves_no_partial_output(self):
        make_tar(self.archive, [("../escape.pcap", b"bytes", "file")])
        output = self.root / "new-output"
        with self.assertRaises(ValueError):
            extract_external_pcap.extract_archive(self.archive, output, "fixture")
        self.assertFalse(output.exists())
        self.assertFalse((self.root / "escape.pcap").exists())

    def test_rejects_link_and_cleans_staging_directory(self):
        make_tar(self.archive, [
            ("a.pcap", b"bytes", "file"),
            ("link.pcap", b"a.pcap", "symlink"),
        ])
        output = self.root / "new-output"
        with self.assertRaises(ValueError):
            extract_external_pcap.extract_archive(self.archive, output, "fixture")
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".pcap-stage-*")), [])

    def test_rejects_archive_or_destination_outside_workspace(self):
        make_tar(self.archive, [("a.pcap", b"bytes", "file")])
        with tempfile.TemporaryDirectory() as outside:
            with self.assertRaises(ValueError):
                extract_external_pcap.extract_archive(self.archive, pathlib.Path(outside) / "out", "fixture")


if __name__ == "__main__":
    unittest.main()
