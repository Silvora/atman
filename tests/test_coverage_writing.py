import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from src.alignment.sources.writing import corrected, direct_form, pair_examples, polite_examples, request_revisions
from src.alignment.sources.structured import TRAIN_MEMBER


class WritingCoverageTests(unittest.TestCase):
    def test_distinct_polite_requests_can_share_one_reference_answer(self):
        first = "这家图书馆几点开门？"
        second = "图书馆的开门时间是什么时候？"
        answer = "请问这家图书馆几点开门？"
        pairs = [(first, answer, "1"), (second, answer, "2"), (first, answer, "3")]
        with patch("src.alignment.sources.writing.pair_examples", side_effect=[iter(pairs), iter(())]), \
                patch("src.alignment.sources.writing.dialogue_examples", side_effect=[iter(()), iter(())]):
            rows = list(polite_examples(Path(".")))
        self.assertEqual([r["original_prompt"] for r in rows], [first, second])

    def test_applies_upstream_edits_and_rejects_out_of_bounds(self):
        self.assertEqual(corrected("喝水", {"Insert": [{"pos": -1, "tag": "INS_1", "label": "先"}]}), "先喝水")
        self.assertEqual(corrected("喝茶水", {"Modify": [{"pos": 1, "tag": "MOD_2+DEL_1", "label": "茶"}]}), "喝茶")
        self.assertIsNone(corrected("喝水", {"Modify": [{"pos": 1, "tag": "MOD_4", "label": "茶"}]}))

    def test_politeness_preserves_content_and_excludes_invalid_matches(self):
        self.assertEqual(direct_form("您好，请问下周六上午哪趟车去苏州？"), "下周六上午哪趟车去苏州？")
        self.assertEqual(direct_form("您能帮我预订下周六的火车票吗？"), "帮我预订下周六的火车票。")
        self.assertIsNone(direct_form("小张能不能按时来到车站？"))
        self.assertIsNone(direct_form("你好，你能这个银行能办理信用卡呢？"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with ZipFile(path / "lcqmc.zip", "w") as out:
                out.writestr("lcqmc/dev.tsv", "文本一\t文本二\t1\n")
                out.writestr("lcqmc/train.tsv", "明天上午的车票有几张？\t请问，明天上午的车票有几张？\t1\n哪一辆校车到南站？\t请问，北站早班车几点发车？\t0\n")
            pairs = list(pair_examples(path, "lcqmc"))
        self.assertEqual(pairs[0][2], "train.tsv:1:pair:1")
        self.assertEqual(pairs[1][:2], ("北站早班车几点发车？", "请问，北站早班车几点发车？"))
        self.assertTrue(pairs[1][2].endswith(":request:1"))

    def test_revision_uses_updated_slot_in_same_dialogue(self):
        def turn(utterance, value):
            return {"transcript": utterance, "turn_label": [["车票-目的地", value]]}
        data = [{"dialogue_idx": "a", "dialogue": [turn("我想买一张到苏州的车票。", "苏州"), turn("其实我改主意了，去南京。", "南京")]}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with ZipFile(path / "risawoz_dst.zip", "w") as out:
                out.writestr(TRAIN_MEMBER, json.dumps(data))
            row, = list(request_revisions(path))
        self.assertEqual(row["messages"][-1]["content"], "我想买一张到南京的车票。")
        self.assertEqual(row["source_ref"], "a:0-1:车票-目的地")
