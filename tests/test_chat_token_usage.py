import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from fastapi.testclient import TestClient
from transformers import AutoTokenizer

from scripts import eval_toolcall, serve_openai_api as api


class TokenUsageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[1] / "model"))

    def setUp(self):
        self.completion = self.tokenizer.encode("结果是四。", add_special_tokens=False) + [self.tokenizer.eos_token_id]
        self.request = {"model": "minimind", "messages": [{"role": "user", "content": "2+2?"}]}
        runtime = patch.multiple(api, create=True, model=Mock(), tokenizer=self.tokenizer, device="cpu")
        runtime.start()
        self.addCleanup(runtime.stop)
        self.client = TestClient(api.app)
        self.addCleanup(self.client.close)

        def generate(input_ids, streamer=None, **kwargs):
            self.prompt_tokens = input_ids.shape[1]
            tail = torch.tensor([self.completion])
            if streamer is not None:
                streamer.put(input_ids)
                for token in tail[0]:
                    streamer.put(token[None])
                streamer.end()
            return torch.cat([input_ids, tail], dim=1)

        api.model.generate.side_effect = generate

    def frames(self, **options):
        response = self.client.post("/v1/chat/completions", json={**self.request, "stream": True, **options})
        response.raise_for_status()
        return [json.loads(line[6:]) for line in response.text.splitlines()
                if line.startswith("data: ") and line[6:] != "[DONE]"]

    def expected(self):
        return {"prompt_tokens": self.prompt_tokens, "completion_tokens": len(self.completion),
                "total_tokens": self.prompt_tokens + len(self.completion)}

    def test_nonstream_counts_actual_input_and_completion_ids_including_eos(self):
        response = self.client.post("/v1/chat/completions", json={**self.request, "stream": False})
        response.raise_for_status()
        self.assertEqual(response.json()["usage"], self.expected())
        self.assertEqual(response.json()["choices"][0]["message"]["content"], "结果是四。")

    def test_stream_appends_one_usage_frame_only_when_requested(self):
        for options in ({}, {"stream_options": {"include_usage": False}}):
            default = self.frames(**options)
            self.assertTrue(all(frame["choices"] and "usage" not in frame for frame in default))

        frames = self.frames(stream_options={"include_usage": True})
        self.assertTrue(all(frame["usage"] is None for frame in frames[:-1]))
        self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(frames[-1]["choices"], [])
        self.assertEqual(frames[-1]["usage"], self.expected())

    def test_generation_error_does_not_emit_completed_usage(self):
        api.model.generate.side_effect = RuntimeError("generation stopped")
        frames = self.frames(stream_options={"include_usage": True})
        self.assertTrue(any("error" in f for f in frames))
        self.assertFalse(any(f.get("usage") is not None for f in frames))

    def test_evaluator_accepts_a_usage_only_trailer(self):
        response = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="4", tool_calls=None))]),
                    SimpleNamespace(choices=[], usage=SimpleNamespace(total_tokens=25))]
        client = Mock()
        client.chat.completions.create.return_value = response
        opts = SimpleNamespace(api_model="minimind", temperature=0.0, top_p=1.0)
        with redirect_stdout(io.StringIO()):
            answer, calls = eval_toolcall.chat_api(client, [], [], opts)
        self.assertEqual(answer, "4")
        self.assertFalse(calls)
