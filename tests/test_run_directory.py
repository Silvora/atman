"""Use temporary directories to verify how a fresh run handles an existing writer."""
import os
from pathlib import Path
import tempfile
import unittest

from src.utils.run_directory import fresh_output_directory


class RunDirectoryTests(unittest.TestCase):
    def test_fixed_directory_excludes_concurrent_writers(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "model"
            with fresh_output_directory(output) as first:
                (first / "latest.pt").write_bytes(b"existing weights")
                with self.assertRaises(FileExistsError), fresh_output_directory(output):
                    self.fail("Two processes acquired the same output path")
                self.assertEqual(first, output.resolve())
                self.assertFalse(output.is_symlink())
            with fresh_output_directory(output) as second:
                self.assertEqual(first, second)
                (second / "latest.pt").write_bytes(b"new weights")
            self.assertEqual(list(output.parent.glob("model_*")), [])
            with self.assertRaisesRegex(RuntimeError, "interrupted"), fresh_output_directory(output):
                raise RuntimeError("interrupted")
            self.assertEqual((output / "latest.pt").read_bytes(), b"new weights")

    def test_never_follows_old_output_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "model"
            target = Path(tmp) / "original"
            target.mkdir()
            output.symlink_to(target, target_is_directory=True)
            with self.assertRaises(ValueError), fresh_output_directory(output):
                self.fail("linked directory accepted")
            output.unlink()
            output.mkdir()
            (output / "best.pt").symlink_to(target / "best.pt")
            with self.assertRaises(ValueError), fresh_output_directory(output):
                self.fail("linked checkpoint accepted")
            self.assertEqual(list(target.iterdir()), [])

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
            self.assertEqual(list(output.parent.glob("model_*")), [])
            self.assertEqual((output / "latest.pt").read_bytes(), b"new")
