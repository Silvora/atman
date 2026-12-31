"""用固定回复校验评测器本身，不将这些通过率当作真实模型成绩。"""

from datetime import datetime
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.agents.router import route
from src.benchmarks.agent import RecordedInference, evaluate_case, load_cases
from src.benchmarks.metrics import decision, matches, summarize
from src.benchmarks.report import write_report
from src.harness.inference import Inference, ROOT
from src.harness.permissions import LOCAL


def reply(obj, *, stopped=True):
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    return {"answer": text, "stopped": stopped, "generated_tokens": 8,
            "stop_reason": "end" if stopped else "limit"}


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = json.loads((ROOT / "configs/benchmark.json").read_text())["agent"]
        cls.instant = datetime.fromisoformat(config["clock_utc"])
        cls.cases = {case["id"]: case for case in load_cases(ROOT / config["suite"], cls.instant)}

    def run_case(self, case, replies):
        with patch.object(Inference, "__call__", side_effect=replies) as generate:
            row = evaluate_case(case, RecordedInference("s", device="cpu"), self.instant)
        self.assertEqual(generate.call_count, len(replies))
        self.assertTrue(all(call.kwargs.get("cancel") is not None for call in generate.call_args_list))
        prompt = json.loads(generate.call_args_list[0].args[0][-1]["content"])
        self.assertEqual(prompt, {"目标": case["messages"][0]["content"], "可用工具": ["calculator", "convert", "datetime"],
                                  "已完成": [], "错误": ""})
        return row

    def test_reference_actions_work_through_real_harness(self):
        rows = []
        for case in self.cases.values():
            with self.subTest(case=case["id"]):
                calls = [reply(action) for action in case["actions"]]
                if case.get("fail_once"):
                    calls.insert(0, calls[0])
                # 单步规则题会在调用完成后直接结束，不再向模型请求 finish。
                if route(case["messages"][0]["content"]).tool not in LOCAL:
                    calls.append(reply({"finish": True}))
                row = self.run_case(case, calls)
                self.assertTrue(row["scores"]["task_success"], row)
                self.assertEqual(row["usage"]["tokens"], 8 * len(calls))
                rows.append(row)
        summary = summarize(rows)
        self.assertEqual(summary["task_success"]["passed"], len(self.cases))
        self.assertEqual(summary["fault_recovered"], {"passed": 4, "total": 4, "rate": 1})
        self.assertEqual(summary["model_finish"]["total"], 18)
        self.assertEqual(summary["tool_execution"]["total"] - summary["tool_execution"]["passed"], 4)

    def test_retry_does_not_fix_first_decision_score(self):
        case = self.cases["calc-01"]
        wrong = reply({"tool": "calculator", "arguments": {"expression": "40+0"}})
        row = self.run_case(case, [wrong, reply(case["actions"][0])])
        self.assertTrue(row["scores"]["first_tool_correct"])
        self.assertFalse(row["scores"]["first_arguments_correct"])
        self.assertEqual(row["events"][0]["code"], "mismatched_call")
        self.assertTrue(row["scores"]["recovered"])
        self.assertIsNone(row["scores"]["model_finish"])

    def test_right_answer_without_requested_steps_is_not_a_pass(self):
        case = self.cases["multi-01"]
        row = self.run_case(case, [reply(case["actions"][1]), reply({"finish": True})])
        self.assertTrue(row["scores"]["answer_correct"])
        self.assertFalse(row["scores"]["first_tool_correct"])
        self.assertFalse(row["scores"]["task_success"])

    def test_no_action_is_not_an_execution_or_fault(self):
        case = self.cases["retry-01"]
        row = self.run_case(case, [reply({"目标": "原样复述"})] * 3)
        self.assertTrue(row["scores"]["first_json_object"])
        self.assertFalse(row["scores"]["first_call_valid"])
        self.assertNotIn("原样复述", str(row))
        summary = summarize([row])
        self.assertEqual(summary["first_formats"], {"request_fields": 1})
        self.assertIsNone(summary["tool_execution"]["rate"])
        self.assertIsNone(summary["fault_recovered"]["rate"])
        self.assertEqual(summary["task_success"]["total"], 1)

    def test_format_and_argument_checks(self):
        reference = self.cases["calc-05"]["actions"][0]
        self.assertTrue(matches("calculator", {"expression": "26 × (37)"}, reference))
        self.assertFalse(matches("calculator", {"expression": "962+0"}, reference))
        self.assertEqual(decision(reply(reference, stopped=False))["format"], "truncated")
        self.assertEqual(decision(reply('{"tool":"bad","tool":"calculator","arguments":{}}'))["format"], "invalid_json")
        self.assertEqual(decision(reply({"tool": "convert", "arguments": {"value": 3}}))["format"], "other_object")
        self.assertEqual(decision(reply({"finish": True}))["format"], "finish")

    def test_suite_validation_and_atomic_report(self):
        case = self.cases["time-01"]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "suite.jsonl"
            for inputs in ([], [case, case], [{**case, "expected": "坏答案"}], [{**case, "actions": []}]):
                path.write_text("\n".join(map(json.dumps, inputs)))
                with self.assertRaises(ValueError):
                    load_cases(path, self.instant)
            row = self.run_case(case, [reply(case["actions"][0])])
            out = Path(temp) / "reports/agent_s.json"
            write_report(out, {}, [row], summarize)
            previous = out.read_bytes()
            self.assertEqual(json.loads(previous)["by_category"]["时间"]["task_success"]["passed"], 1)
            with self.assertRaises(ValueError):
                write_report(out, {"bad": float("nan")}, [row], summarize)
            self.assertEqual(out.read_bytes(), previous)

    def test_cli_rejects_ambiguous_or_repeated_gpus(self):
        for args in ("agent s 0,1", "agent both 1,1", "agent both 0,1,2", "model x cpu", "agent m -1"):
            proc = subprocess.run(["bash", str(ROOT / "scripts/benchmark.sh"), *args.split()],
                                  cwd=ROOT.parent, capture_output=True, timeout=5)
            self.assertEqual(proc.returncode, 2, args)
