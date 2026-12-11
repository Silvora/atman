from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from src.alignment.sources.structured import (DISTINGUISH, ORDER, NUMBER, ner_tasks, ordinal, rail_codes, table_tasks)


class TestLookupCoverage(unittest.TestCase):
    def test_order_direction_and_bio(self):
        self.assertEqual(ordinal(["首", "中", "末"], 1), ("倒数第1", "末"))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "msra.txt"
            tokens = [(c, "O") for c in "路线依次经过"]
            for place in ("甲山", "乙河", "丙湖"):
                tokens.extend([(place[0], "B-LOC"), (place[1], "I-LOC"), ("，", "O")])
            path.write_text("\n".join(f"{w}\t{tag}" for w, tag in tokens), encoding="utf8")
            entry, = ner_tasks(path)
            self.assertEqual(entry["task"], ORDER)
            self.assertIn(entry["messages"][-1]["content"], {"甲山", "乙河", "丙湖"})

    def test_rail_codes_keep_leading_zero_and_telegraph_letters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rail.json"
            path.write_text(json.dumps({"线": [["线", "某站", "MS", "-ABC", "01234", "路", "省"]]}))
            entry, = rail_codes(path)
            self.assertEqual(entry["task"], NUMBER)
            self.assertIn(entry["messages"][-1]["content"], {"ABC", "01234"})

    def test_table_gold_answer_and_ambiguous_variant(self):
        data = {"id":"book","header":["作品","作者"],"rows":[["春分","青松"],["夏至","碧水"],["清明","言舟"],["立秋","久安"]]}
        sql = {"table_id":"book","question":"作品春分的作者是谁？","sql":{"agg":[0],"sel":[1],"conds":[[0,2,"春分"]]}}
        with tempfile.TemporaryDirectory() as tmp:
            t, q = (Path(tmp)/s for s in ("tables", "questions"))
            t.write_text(json.dumps(data)); q.write_text(json.dumps(sql))
            result = list(table_tasks(t,q))
            verified = [r for r in result if r["task"] == DISTINGUISH]
            self.assertEqual([r["messages"][-1]["content"] for r in verified], ["青松"])
            self.assertEqual(verified[0]["original_prompt"], sql["question"])
            data["rows"].append(["春分", "何人"])
            t.write_text(json.dumps(data))
            self.assertFalse(any(r["task"] == DISTINGUISH for r in table_tasks(t,q)))
