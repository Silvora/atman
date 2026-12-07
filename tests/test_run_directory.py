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
            with fresh_output_directory(output):
                (output / "latest.pt").write_bytes(b"existing weights")
                with self.assertRaises(FileExistsError), fresh_output_directory(output):
                    self.fail("Two processes acquired the same output path")
                self.assertFalse(list(output.parent.glob("model.previous-*")))
            with fresh_output_directory(output):
                self.assertFalse((output / "latest.pt").exists())
                previous, = output.parent.glob("model.previous-*")
                self.assertEqual((previous / "latest.pt").read_bytes(), b"existing weights")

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
