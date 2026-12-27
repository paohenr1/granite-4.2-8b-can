import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ollama_eval


class OllamaTests(unittest.TestCase):
    def test_resume_preserves_raw_response_and_rejects_changed_inputs(self):
        sample = {"id": "item", "prompt": "prepared prompt", "tokens": 10}
        settings = {"digest": "original"}
        response = {"response": "divide(10, 2)", "done": True, "done_reason": "stop"}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "01.json"
            with patch.object(ollama_eval, "api", return_value=response):
                ollama_eval.completion(sample, path, settings)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["response"], response)
            self.assertEqual(ollama_eval.completion(sample, path, settings), response)
            with self.assertRaisesRegex(ValueError, "changed"):
                ollama_eval.completion(dict(sample, prompt="new"), path, settings)
            with self.assertRaisesRegex(ValueError, "changed"):
                ollama_eval.completion(sample, path, {"digest": "new"})
