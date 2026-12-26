import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import finqa
import prepare


class PreparationTests(unittest.TestCase):
    def test_prompt_excludes_labels_and_preserves_table(self):
        row = {"id": "case", "pre_text": ["USD millions"], "post_text": ["Unaudited"],
               "table": [["year", "2025"], ["sales", "231"]],
               "qa": {"question": "What were sales?", "program": "SECRET",
                      "answer": "SECRET", "gold_inds": {"table_1": "SECRET"}}}
        tok = prepare.tokenizer()
        sample = prepare.prepare(row, tok)
        prompt = sample["prompt"]
        self.assertNotIn("SECRET", prompt)
        self.assertIn("USD millions\nyear | 2025\nsales | 231\nUnaudited\nQuestion: What were sales?", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think></think>"))
        tokens = tok.apply_chat_template(prepare.messages(row), add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)
        self.assertEqual(sample["tokens"], len(tokens))
        self.assertEqual(tok.encode(prompt, add_special_tokens=False), tokens)

    def test_corrupt_cached_file_is_rejected(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                finqa.artifact("unused", path, prepare.FILES["config.json"])
