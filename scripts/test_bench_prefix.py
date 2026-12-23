import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


bench = runpy.run_path(str(Path(__file__).with_name("bench-prefix.py")))


def stream(text, cached, finish="stop"):
    def line(**payload):
        return b"data: " + json.dumps(payload).encode() + b"\n"
    return [
        line(choices=[dict(delta=dict(reasoning_content="intermediate"))]),
        line(choices=[dict(delta=dict(content=text))]),
        line(choices=[dict(delta={}, finish_reason=finish)]),
        line(usage=dict(prompt_tokens=141, completion_tokens=33,
                        prompt_tokens_details=dict(cached_tokens=cached))),
        b"data: [DONE]\n",
    ]


class TestPrefixBench(unittest.TestCase):
    def run_fixture(self, answers, hits, direct=False):
        out = StringIO()
        with patch("http.client.HTTPConnection") as conn, redirect_stdout(out):
            client = conn.return_value
            client.getresponse.return_value.status = 200
            client.getresponse.return_value.__iter__.side_effect = [
                iter(stream(answer, hit)) for answer, hit in zip(answers, hits)
            ]
            bench["run"](21996, True, compact=True, direct=direct)
            requests = [json.loads(call.args[2]) for call in client.request.call_args_list]
        return requests, [json.loads(row) for row in out.getvalue().splitlines()]

    def test_reasoning_and_control_use_identical_inputs(self):
        args = (["8", "9", "10", "11", "8"], [0, 0, 128, 128, 141])
        normal, rows = self.run_fixture(*args)
        control, _ = self.run_fixture(*args, direct=True)
        self.assertEqual([r["text"] for r in rows], args[0])
        self.assertEqual(normal[0], normal[-1])
        for a, b in zip(normal, control):
            self.assertEqual(a["messages"], b["messages"])
            self.assertEqual((a["think"], a["max_tokens"]), (True, 160))
            self.assertEqual((b["think"], b["max_tokens"]), (False, 8))

    def test_repetition_fails_even_with_hits(self):
        with self.assertRaisesRegex(RuntimeError, "incorrect answers"):
            self.run_fixture(["9"]*5, [0, 0, 128, 128, 141])

    def test_incomplete_answer_fails(self):
        with patch("http.client.HTTPConnection") as conn:
            response = conn.return_value.getresponse.return_value
            response.status = 200
            response.__iter__.return_value = stream("8", 0, "length")
            with self.assertRaisesRegex(RuntimeError, "incomplete answer"):
                bench["measure"](21996, "test")


if __name__ == "__main__":
    unittest.main()
