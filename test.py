import json
import tempfile
import unittest
from pathlib import Path

from language_gpt import ConversationMemory, process
from restorer import DiacriticRestorer, has_diacritics, remove_diacritics
from clr import CLR


class DiacriticRestorerTests(unittest.TestCase):
    def setUp(self):
        self.restorer = DiacriticRestorer(beam_size=10)

    def test_restores_context_with_bigram_model(self):
        result = self.restorer.restore("toi yeu viet nam")
        self.assertEqual(result["text"], "tôi yêu Việt Nam")
        self.assertEqual(result["status"], "WARNING")
        self.assertEqual(result["unknown_words"], [])

    def test_preserves_whitespace_punctuation_and_case(self):
        result = self.restorer.restore("  HOM nay troi dep qua! ")
        self.assertEqual(result["text"], "  HÔM nay trời đẹp quá! ")
        self.assertEqual(self.restorer.restore("BAN RAT VUI")["text"], "BẠN RẤT VUI")

    def test_reports_unknown_and_ambiguous_words(self):
        result = self.restorer.restore("toi xyz")
        self.assertEqual(result["unknown_words"], ["xyz"])
        self.assertIn("toi", result["uncertain_words"])
        self.assertEqual(result["status"], "WARNING")

    def test_keeps_already_accented_words_and_empty_input(self):
        self.assertEqual(self.restorer.restore("Tôi yêu!")["text"], "Tôi yêu!")
        self.assertEqual(self.restorer.restore("")["status"], "PASS")

    def test_simple_mode_uses_unigram_and_preserves_case(self):
        self.assertEqual(self.restorer.restore_simple("BAN"), "BẠN")

    def test_normalization_handles_vietnamese_d(self):
        self.assertEqual(remove_diacritics("Đặng"), "Dang")
        self.assertTrue(has_diacritics("đẹp"))

    def test_invalid_counts_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "accent.json").write_text(
                json.dumps({"toi": ["tôi"]}), encoding="utf-8"
            )
            (root / "unigram.json").write_text(
                json.dumps({"tôi": -1}), encoding="utf-8"
            )
            (root / "bigram.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finite non-negative"):
                DiacriticRestorer(
                    root / "accent.json",
                    root / "unigram.json",
                    root / "bigram.json",
                )

    def test_engine_process_returns_restorer_result(self):
        result = process("toi yeu viet nam")
        self.assertEqual(result["text"], "tôi yêu Việt Nam")
        self.assertIn("status", result)
        self.assertIn("uncertain_words", result)

    def test_conversation_memory_carries_context_across_turns(self):
        memory = ConversationMemory()
        first = memory.process("toi yeu", "conversation-1")
        second = memory.process("viet", "conversation-1")
        independent = memory.process("viet", "conversation-2")

        self.assertEqual(first["text"], "tôi yêu")
        self.assertEqual(second["text"], "Việt")
        self.assertEqual(independent["text"], "viết")
        self.assertEqual(second["turn"], 2)
        self.assertEqual(independent["turn"], 1)
        self.assertEqual(independent["session_id"], "conversation-2")

    def test_conversation_memory_limits_retained_turns(self):
        memory = ConversationMemory(max_turns=2)
        memory.process("xin chao", "conversation")
        memory.process("ban rat vui", "conversation")
        latest = memory.process("toi muon", "conversation")
        self.assertEqual(latest["turn"], 3)


class CLRTests(unittest.TestCase):
    def test_fingerprint_is_stable_and_rejects_non_json_values(self):
        clr = CLR()
        self.assertEqual(
            clr.fingerprint({"a": 1, "b": 2}),
            clr.fingerprint({"b": 2, "a": 1}),
        )
        with self.assertRaisesRegex(ValueError, "fingerprint error"):
            clr.fingerprint({"value": float("nan")})

    def test_cache_is_function_aware_and_respects_lru_limit(self):
        clr = CLR(cache_limit=2)

        def first(data):
            return data["value"]

        def second(data):
            return -data["value"]

        self.assertEqual(clr.run("key", {"value": 3}, first), (3, "COMPUTED"))
        self.assertEqual(clr.run("key", {"value": 3}, first), (3, "CACHE"))
        self.assertEqual(clr.run("key", {"value": 3}, second), (-3, "COMPUTED"))
        clr.run("another", {"value": 4}, first)
        clr.run("third", {"value": 5}, first)
        self.assertEqual(clr.cache_size(), 2)
        self.assertEqual(clr.cache_stats()["evictions"], 1)

    def test_process_recomputes_when_validation_fails_and_falls_back(self):
        clr = CLR()
        calls = []

        def compute(data):
            calls.append(data["value"])
            return len(calls)

        first = clr.process("key", {"value": 1}, compute, lambda result: result == 1)
        second = clr.process(
            "key",
            {"value": 1},
            compute,
            lambda result: False,
            raise_on_error=False,
        )
        self.assertEqual(first["source"], "COMPUTED")
        self.assertEqual(second["source"], "ERROR")
        self.assertEqual(calls, [1, 1])
        self.assertEqual(clr.cache_size(), 0)

    def test_deep_delta_and_prune(self):
        changes = CLR.deep_delta({"nested": {"value": 1}}, {"nested": {"value": 2}})
        self.assertEqual(changes[".nested.value"]["new"], 2)
        self.assertEqual(CLR.prune({"keep": 1, "drop": 2}, {"keep"}), {"keep": 1})


if __name__ == "__main__":
    unittest.main()
