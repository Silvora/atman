"""在临时目录验证后台日志的重用和并发保护。"""
from pathlib import Path
import fcntl
import sys
import tempfile
import unittest

from src.utils.background import launch


class BackgroundTests(unittest.TestCase):
    def test_fixed_log_cannot_be_truncated_by_second_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "logs" / "sft_m.log"
            log.parent.mkdir()
            log.write_text("old contents")
            with log.open("rb") as active:
                fcntl.flock(active, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(FileExistsError):
                    launch(log, [sys.executable, "-c", "pass"])
                self.assertEqual(log.read_text(), "old contents")
            with launch(log, [sys.executable, "-c", "print('new')"]) as child:
                self.assertEqual(child.wait(timeout=10), 0)
            self.assertEqual(log.read_text(), "new\n")
            self.assertEqual(list(log.parent.iterdir()), [log])
            self.assertFalse(log.is_symlink())

    def test_log_link_cannot_overwrite_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "keep"
            target.write_text("keep")
            log = Path(tmp) / "tokenizer.log"
            log.symlink_to(target)
            with self.assertRaises(ValueError):
                launch(log, [sys.executable, "-c", "pass"])
            self.assertEqual(target.read_text(), "keep")
