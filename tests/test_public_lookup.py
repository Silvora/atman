import re
import unittest

from src.alignment.sources.structured import lookup


class LookupTests(unittest.TestCase):
    def test_ordinal_uses_document_order_and_rejects_missing_annotations(self):
        acts = [("Inform", "景点", "周边景点", place) for place in ("丙馆", "甲馆", "乙馆")]
        task, question, answer, _ = lookup("附近有乙馆、丙馆和甲馆。", acts)
        self.assertEqual(task, "顺序读取")
        index = int(re.search(r"第(\d+)项", question)[1])
        ordered = ["乙馆", "丙馆", "甲馆"]
        self.assertEqual(answer, ordered[-index] if "倒数" in question else ordered[index - 1])
        for text in ("附近有乙馆、丁馆、丙馆和甲馆。", "我推荐乙馆，另外乙馆、丙馆和甲馆。", "只有丙馆和甲馆。"):
            self.assertIsNone(lookup(text, acts))

    def test_phone_requires_exact_unambiguous_annotated_landline(self):
        phone = "010-60000000"
        acts = [("Inform", "酒店", "电话", phone)]
        self.assertEqual(lookup("酒店的联系电话是" + phone, acts)[2], phone)
        self.assertIsNone(lookup("暂时没有电话号码", acts))
        self.assertIsNone(lookup("电话是" + phone + "或010-61111111", acts))
        self.assertIsNone(lookup("电话是" + phone + "1234", acts))
        self.assertIsNone(lookup("手机号是13900000000", [("Inform", "酒店", "电话", "13900000000")]))
