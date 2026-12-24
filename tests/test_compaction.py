import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import unittest
from cascaded_bt_ucb import ContextCompactor


class CompactionTests(unittest.TestCase):
    def test_ascii_estimate(self):
        self.assertEqual(ContextCompactor.estimate_tokens("a" * 38), 10)

    def test_cjk_estimate(self):
        self.assertGreater(ContextCompactor.estimate_tokens("你好" * 20), 20)

    def test_trigger(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.5)
        self.assertTrue(c.should_compact([{"role": "user", "content": "x" * 200}]))

    def test_no_trigger_returns_copy(self):
        c = ContextCompactor(context_limit=10000)
        messages = [{"role": "user", "content": "hello"}]
        result = c.compact(messages, "a factual summary with enough content")
        self.assertFalse(result.compacted)
        self.assertIsNot(result.messages, messages)

    def test_prefix_preserved(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.1, retained_steps=1)
        messages = [{"role": "system", "content": "policy"}] + [{"role": "user", "content": "x" * 300}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "y" * 30}]
        result = c.compact(messages, "facts and constraints from earlier turns")
        self.assertTrue(result.compacted)
        self.assertEqual(result.messages[0]["content"], "policy")
        self.assertIn("Context summary", result.messages[1]["content"])

    def test_malformed_summary_rolls_back(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.1, retained_steps=1)
        original = [{"role": "user", "content": "x" * 300}, {"role": "user", "content": "y" * 300}]
        result = c.compact(original, "")
        self.assertFalse(result.compacted)
        self.assertEqual(result.messages, original)

    def test_later_system_messages_are_not_duplicated(self):
        c = ContextCompactor(context_limit=1000, trigger_ratio=.1, retained_steps=1)
        messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": "x" * 900},
                    {"role": "system", "content": "old note"}, {"role": "user", "content": "now"},
                    {"role": "system", "content": "new note"}]
        result = c.compact(messages, "facts and constraints from earlier turns")
        self.assertEqual([m["content"] for m in result.messages], [
            "policy", "old note", "[Context summary]\nfacts and constraints from earlier turns", "now", "new note"])

    def test_tail_is_capped_by_tokens_but_keeps_the_last_step(self):
        c = ContextCompactor(context_limit=1000, trigger_ratio=.1, retained_steps=4, retained_ratio=.18)
        messages = [{"role": "user", "content": str(i) + "x" * 400} for i in range(8)]
        result = c.compact(messages, "facts and constraints from earlier turns")
        self.assertEqual(result.messages[1:], messages[-1:])

    def test_a_result_that_is_not_smaller_is_refused(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.1, retained_steps=1)
        original = [{"role": "user", "content": "x" * 60}, {"role": "user", "content": "y" * 60}]
        result = c.compact(original, "long summary " * 40)
        self.assertFalse(result.compacted)
        self.assertEqual(result.messages, original)

    def test_tool_choice_none(self):
        request = ContextCompactor().build_summary_request([{"role": "user", "content": "facts"}])
        self.assertEqual(request["tool_choice"], "none")
        self.assertEqual(request["thinking_budget_tokens"], 0)

    def test_rollback_accepts_smaller(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.1, retained_steps=1)
        original = [{"role": "user", "content": "x" * 300}, {"role": "user", "content": "y" * 300}]
        result = c.compact(original, "facts and constraints from earlier turns")
        self.assertEqual(c.rollback(result, original), result.messages)

    def test_rollback_rejects_large(self):
        c = ContextCompactor(context_limit=100, trigger_ratio=.1, retained_steps=1)
        original = [{"role": "user", "content": "x" * 300}, {"role": "user", "content": "y" * 300}]
        result = c.compact(original, "facts and constraints from earlier turns")
        result = result.__class__(result.messages, 9999, True, result.preserved_prefix, result.summary)
        self.assertEqual(c.rollback(result, original), original)


if __name__ == "__main__": unittest.main()
