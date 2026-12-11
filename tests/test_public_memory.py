import json
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from src.alignment.sources.structured import MEMORY, UPDATE, TRAIN_MEMBER, dialogue_rows, memory_rows


def turn(user, reply_to_previous, value, annotated=True):
    pair = ["天气-城市", value]
    return {"transcript": user, "system_transcript": reply_to_previous,
            "belief_state": [{"act": "inform", "slots": [pair]}],
            "turn_label": [pair] if annotated else []}


class MemoryTests(unittest.TestCase):
    def test_history_and_updated_state(self):
        inputs = {
            "dialogue_idx": "id-439",
            "dialogue": [turn("问 苏州 的 天气", "", "苏州"),
                         turn("明天 呢", "我 看看", "苏州", False),
                         turn("改查 南京", "多云", "南京"),
                         turn("谢谢", "明天 会 下雨", "南京", False)],
        }
        examples = {row["task"]: row["messages"] for row in dialogue_rows(inputs)}
        self.assertEqual(examples[MEMORY][-1]["content"], "苏州")
        self.assertEqual(examples[UPDATE][-1]["content"], "南京")
        self.assertNotIn("改查南京", [m["content"] for m in examples[MEMORY]])
        self.assertEqual(examples[UPDATE][1]["content"], "我看看")
        self.assertEqual(examples[UPDATE][-3]["content"], "明天会下雨")

    def test_only_official_training_member_and_explicit_values(self):
        sample = {"dialogue_idx": "train", "dialogue": [
            turn("我想找个地方", "", "南京"), turn("明天", "行", "南京", False),
            turn("好", "多云", "南京", False)]}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "risawoz.zip"
            with ZipFile(path, "w") as archive:
                archive.writestr(TRAIN_MEMBER, json.dumps([sample]))
                archive.writestr("task2-data-DST/dst_all_test600_new.json", b"not JSON")
            self.assertEqual(list(memory_rows(path)), [])
