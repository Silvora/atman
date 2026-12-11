"""Use temporary directories to verify how a fresh run handles an existing writer."""
import os
from pathlib import Path
import tempfile
import unittest

from src.run_directory import fresh_output_directory


class RunDirectoryTests(unittest.TestCase):
    def test_live_writer_cannot_be_rotated(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "model"
            with fresh_output_directory(output) as first:
                (first / "latest.pt").write_bytes(b"existing weights")
                with self.assertRaises(FileExistsError), fresh_output_directory(output):
                    self.fail("Two processes acquired the same output path")
                self.assertFalse(output.exists())
            self.assertEqual(output.resolve(), first)
            with fresh_output_directory(output) as second:
                self.assertEqual(output.resolve(), first)
                self.assertRegex(second.name, r"^model_\d{8}T\d{12}Z$")
                (second / "latest.pt").write_bytes(b"new weights")
            self.assertEqual(output.resolve(), second)
            self.assertEqual((first / "latest.pt").read_bytes(), b"existing weights")
            with self.assertRaisesRegex(RuntimeError, "interrupted"), fresh_output_directory(output):
                raise RuntimeError("interrupted")
            self.assertEqual(output.resolve(), second)

    @unittest.skipUnless(os.name == "posix", "POSIX directory locks")
    def test_existing_legacy_writers(self):
        import fcntl
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "model"
            output.mkdir()
            marker = output / ".training.lock"
            marker.write_text(str(os.getpid()))
            with self.assertRaises(FileExistsError), fresh_output_directory(output):
                self.fail("An active PID lock was ignored")
            marker.unlink()
            descriptor = os.open(output, os.O_RDONLY)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                with self.assertRaises(FileExistsError), fresh_output_directory(output):
                    self.fail("An active directory lock was ignored")
            finally:
                os.close(descriptor)
            (output / "latest.pt").write_bytes(b"legacy")
            with fresh_output_directory(output) as run:
                self.assertEqual((output / "latest.pt").read_bytes(), b"legacy")
                (run / "latest.pt").write_bytes(b"new")
            archived, = set(output.parent.resolve().glob("model_*")) - {run}
            self.assertEqual((archived / "latest.pt").read_bytes(), b"legacy")
            self.assertEqual((output / "latest.pt").read_bytes(), b"new")
