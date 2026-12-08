import unittest

from src.alignment.coverage_notices import event_example, macao_example, macao_record, plain


class NoticeTests(unittest.TestCase):
    def test_notice_reconstructs_source_sentence_and_keeps_facts(self):
        text = '因馆内设备维护，图书馆将于3月1日上午暂停开放，下午恢复原有服务。'
        record = macao_record({'id': 17, 'date': '2024-01-01T00:00:00',
                               'title': {'rendered': '图书馆暂停开放'}, 'content': {'rendered': '<p>'+text+'</p>'}})
        prompt, answer, ref = macao_example(record)
        self.assertEqual(answer, text)
        self.assertNotIn(text, prompt)
        self.assertIn('3月1日上午', prompt)
        self.assertIn('设备维护', prompt)
        self.assertIn('下午恢复原有服务', prompt)
        self.assertTrue(ref.endswith('/17/'))
        self.assertIsNone(macao_example(dict(record, title='市民参观活动圆满结束')))
        self.assertIsNone(macao_example(dict(record, body='报名统计：截至中午共收到八百项申请，已经收到四百份同意书。')))

    def test_event_card_uses_only_published_event_fields(self):
        event = dict(titlec='戶外音樂會', predateC='2024年6月8日下午三時', presenterorgc='公園樂團',
                     remarkc='請提早入場。\n歡迎當日參觀。', progtimec='約120分鐘', pricec='', venue='公園廣場',
                     snapshot='20240601-1250', id='10')
        prompt, answer, ref = event_example(event)
        self.assertEqual(answer.splitlines(), ['戶外音樂會', '2024年6月8日下午三時', '公園廣場', '公園樂團', '請提早入場。'])
        self.assertIn('公園廣場', prompt)
        self.assertEqual(ref, '20240601-1250/events.xml#10')
        self.assertIsNone(event_example(dict(event, venue='')))
        self.assertEqual(plain('<p>甲</p><br>乙 &amp; 丙'), '甲\n乙 & 丙')
