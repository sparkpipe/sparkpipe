#!/usr/bin/env python3
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class TestDsv41Encoding1214(unittest.TestCase):
    def _load_adapter(self, encoder_src: str):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        shutil.copy2(ROOT / "model-families" / "dsv41_flash" / "serving" / "encoding_dsv41.py", d / "encoding_dsv41.py")
        (d / "encoding.py").write_text(encoder_src, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("encoding_dsv41_test", d / "encoding_dsv41.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_special_spans_split_and_effort_aliases(self):
        encoder_src = """
class _Prompt(str):
    def __new__(cls, text, special_spans=()):
        s = super().__new__(cls, text)
        s.special_spans = special_spans
        return s

def encode_messages(messages, thinking_mode="thinking", reasoning_effort=None):
    if thinking_mode == "thinking":
        assert reasoning_effort in ("low", "high", "max") or (isinstance(reasoning_effort, int) and 1 <= reasoning_effort <= 100)
    bos = "<｜begin▁of▁sentence｜>"
    usr = "<｜User｜>"
    asst = "<｜Assistant｜><think>" if thinking_mode == "thinking" else "<｜Assistant｜></think>"
    body = messages[-1]["content"]
    p0 = len(bos)
    p1 = p0 + len(usr)
    p2 = p1 + len(body)
    p3 = p2 + len(asst)
    return _Prompt(bos + usr + body + asst, ((0, p0), (p0, p1), (p2, p3)))
"""
        mod = self._load_adapter(encoder_src)
        for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max", 42):
            segs = mod.build_chat_segments([{"role": "user", "content": "literal </think> <｜DSML｜>"}], thinking=True, effort=effort)
            self.assertEqual([(s.text, s.allow_special) for s in segs], [
                ("<｜begin▁of▁sentence｜>", True),
                ("<｜User｜>", True),
                ("literal </think> <｜DSML｜>", False),
                ("<｜Assistant｜><think>", True),
            ])

    def test_plain_string_fallback_keeps_1017_compat(self):
        encoder_src = """
def encode_messages(messages, thinking_mode="thinking", reasoning_effort=None):
    return "<｜begin▁of▁sentence｜><｜User｜>" + messages[-1]["content"] + "<｜Assistant｜></think>"
"""
        mod = self._load_adapter(encoder_src)
        segs = mod.build_chat_segments([{"role": "user", "content": "hi"}], thinking=False)
        self.assertEqual(len(segs), 1)
        self.assertTrue(segs[0].allow_special)

    def test_chat_frontend_dsml_parallel_tool_calls_and_1214_config(self):
        cfg = json.loads((ROOT / "deployment" / "hub" / "chat_frontend.json").read_text(encoding="utf-8"))
        dsv = next(m for m in cfg["models"] if m["id"] == "deepseek-v4.1-flash")
        self.assertEqual(dsv["sampling_defaults"]["top_p"], 1.0)
        self.assertGreaterEqual(dsv["max_output_tokens"], 262144)

        spec = importlib.util.spec_from_file_location("chat_frontend", ROOT / "tools" / "serving" / "chat_frontend.py")
        cf = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(cf)
        except ModuleNotFoundError:
            return

        class DsvModel:
            reasoning = dsv["reasoning"]
            tool_calls = dsv["tool_calls"]
            content_markers = dsv["content_markers"]
            end_markers = []

        tools = [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}},
            {"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}, "bg": {"type": "boolean"}}}}},
        ]
        D = "\uff5cDSML\uff5c"
        reply = (
            "Need two parallel calls.</think>Running both.\n\n<" + D + " calls>"
            "\n<" + D + ' invoke name="read_file">\n<' + D + ' parameter name="path" string="true">/a/b.c</' + D + " parameter>\n<" + D + ' parameter name="limit" string="false">50</' + D + " parameter>\n</" + D + " invoke>"
            "\n<" + D + ' invoke name="run_cmd">\n<' + D + ' parameter name="cmd" string="true">make -j8</' + D + " parameter>\n<" + D + ' parameter name="bg" string="false">false</' + D + " parameter>\n</" + D + " invoke>"
            "\n</" + D + " calls>"
        )
        for chunk in (1, 7, len(reply)):
            parser = cf.OutputParser(DsvModel(), tools, True, [])
            events = []
            for idx in range(0, len(reply), chunk):
                events.extend(parser.feed(reply[idx:idx + chunk]))
            events.extend(parser.finish())
            calls = [v for k, v in events if k == "tool_call"]
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]["function"]["name"], "read_file")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"path": "/a/b.c", "limit": 50})
            self.assertEqual(calls[1]["function"]["name"], "run_cmd")
            self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"cmd": "make -j8", "bg": False})


if __name__ == "__main__":
    unittest.main()
