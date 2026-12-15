import importlib.util
from dataclasses import dataclass
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location("dsv41_publisher_encoding", Path(__file__).with_name("encoding.py"))
_ENCODING = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_ENCODING)
_EFFORT = {"none": 1, "minimal": 25, "low": 50, "medium": 60, "high": 75, "xhigh": 90, "max": 100}

@dataclass(frozen=True)
class EncodeSegment:
    text: str
    allow_special: bool = True

def build_chat_segments(messages, tools=None, add_generation_prompt=True, thinking=True, effort="high", **_):
    if not add_generation_prompt:
        raise ValueError("deepseek-v4.1-flash renders generation prompts only")
    messages = [dict(message) for message in messages]
    if tools:
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": ""})
        messages[0]["tools"] = list(tools)
    eff = effort if isinstance(effort, int) else _EFFORT.get(effort, effort)
    text = _ENCODING.encode_messages(messages, thinking_mode="thinking" if thinking else "chat", reasoning_effort=eff if thinking else None)
    raw, spans = str(text), getattr(text, "special_spans", None)
    if not spans:
        return [EncodeSegment(raw, True)]
    bounds = [0] + [idx for pair in spans for idx in pair] + [len(raw)]
    return [EncodeSegment(raw[a:b], bool(i % 2)) for i, (a, b) in enumerate(zip(bounds, bounds[1:])) if b > a]
