import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from src.alignment.sources.structured import FIELD_TASK, JSON_TASK, _entities, _excerpt, cmrc_rows, entity_rows


class PublicExtractionTests(unittest.TestCase):
    def test_entity_offsets_and_first_mention_order(self):
        text = "甲、乙、甲在京。"
        labels = {"name": {"乙": [[2, 2]], "甲": [[4, 4], [0, 0]]},
                  "address": {"上海": [[6, 6]]}}
        self.assertEqual(_entities(text, labels), {"人名": ["甲", "乙"]})

    def test_single_task_per_cluener_text_and_json_types(self):
        with TemporaryDirectory() as tmp:
            archive_path = Path(tmp, "raw.zip")
            records = []
            for i in range(200):
                text = f"甲、乙合著的书第{i}次加印。"
                records.append({"text": text, "label": {"name": {"甲": [[0, 0]], "乙": [[2, 2]]}}})
            with ZipFile(archive_path, "w") as archive:
                records.append(records[0])
                archive.writestr("train.json", "\n".join(json.dumps(r) for r in records))
                archive.writestr("dev.json", "invalid JSON")
            converted = list(entity_rows(archive_path))
        self.assertEqual(len(converted), 200)
        types = set()
        for row in converted:
            self.assertIn(row["original_prompt"], row["messages"][0]["content"])
            answer = row["messages"][-1]["content"]
            if row["task"] == FIELD_TASK:
                self.assertEqual(answer, "甲")
                continue
            result = json.loads(answer)
            types.add(type(result))
            if isinstance(result, dict):
                for key, value in result.items():
                    types.add(type(value))
                    self.assertEqual(value, {"名称": ["甲", "乙"], "人名": ["甲", "乙"],
                                             "数量": 2, "仅一个": False, "有多个": True}[key])
            else:
                self.assertEqual(result, ["甲", "乙"])
        self.assertEqual(types, {list, dict, int, bool})

    def test_cmrc_preserves_offsets_and_rejects_ambiguous_answers(self):
        context = "苏州有许多园林。"
        valid = {"id": "train-q1", "question": "哪里有园林？",
                 "answers": [{"text": "苏州", "answer_start": 0}]}
        bad = dict(valid, id="train-q2", answers=[{"text": "苏州", "answer_start": 1}])
        ambiguous = dict(valid, id="train-q3", answers=[*valid["answers"], {"text": "园林", "answer_start": 5}])
        data = {"data": [{"paragraphs": [{"context": context, "qas": [valid, bad, ambiguous]}]}]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "cmrc_train.json")
            path.write_text(json.dumps(data), encoding="utf-8")
            result = list(cmrc_rows(path))
        self.assertEqual([r["source_ref"] for r in result], ["train-q1"])
        self.assertEqual(result[0]["original_prompt"], valid["question"])
        value = result[0]["messages"][1]["content"]
        if result[0]["task"] == JSON_TASK:
            value = json.loads(value)["答案"]
        self.assertEqual(value, "苏州")
        self.assertIn(context, result[0]["messages"][0]["content"])

    def test_excerpt_is_contiguous_and_includes_whole_answer(self):
        text = "第一句。第二句。第三句。第四句。"
        excerpt = _excerpt(text, 6, 11, limit=9)
        self.assertEqual(excerpt, "第二句。第三句。")
        self.assertIsNone(_excerpt(text, 6, 11, limit=3))
