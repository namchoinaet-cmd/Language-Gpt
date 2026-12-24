import json
import tempfile
import unittest
from pathlib import Path

from language_gpt import ConversationMemory, process
from restorer import DiacriticRestorer, has_diacritics, remove_diacritics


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


if __name__ == "__main__":
    unittest.main()
