import json
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import infer


class CompletionHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        output, reason = next(self.server.replies)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({
            "choices": [{"text": output, "finish_reason": reason}],
            "usage": {"prompt_tokens": 10},
        }).encode())

    def log_message(self, *args):
        pass


class InferenceTests(unittest.TestCase):
    def test_scoring_and_raw_output(self):
        rows = [{"id": k, "table": [], "qa": {"exe_ans": 3}} for k in "abc"]
        samples = [{"id": k, "prompt": f"case {k}", "tokens": 10} for k in "abc"]
        server = self.enterContext(HTTPServer(("127.0.0.1", 0), CompletionHandler))
        with TemporaryDirectory() as tmp:
            server.requests = []
            server.replies = iter([(" subtract(7, 4)\n", "stop"), ("subtract(4, 7)", "stop"),
                                   ("subtract(7, 4)", "length"), ("add(1, 2)", "stop")])
            thread = Thread(target=server.serve_forever)
            thread.start()
            self.addCleanup(thread.join)
            self.addCleanup(server.shutdown)
            output = Path(tmp) / "run.jsonl"
            score = infer.run(rows, samples, server.server_port, output)
            self.assertEqual(score, dict(total=3, correct=1, missing=0, invalid=1,
                                         execution_accuracy=1/3))
            records = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(records[2]["response"]["choices"][0]["text"], "subtract(7, 4)")
            self.assertEqual(records[2]["program"], "")
            self.assertEqual(server.requests[0][0], "/v1/completions")
            self.assertEqual([body["prompt"] for _, body in server.requests],
                             ["case a", "case b", "case c"])
            with self.assertRaises(FileExistsError):
                infer.run(rows, samples, server.server_port, output)
            with self.assertRaises(ValueError):
                infer.run(rows, samples[:-1], server.server_port, output)
            with self.assertRaisesRegex(ValueError, "Token count mismatch"):
                infer.run(rows[:1], [dict(samples[0], tokens=11)], server.server_port,
                          Path(tmp) / "mismatch.jsonl")
