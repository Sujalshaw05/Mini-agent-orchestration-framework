"""Gemini adapter. The only file that knows about the Google SDK."""
from __future__ import annotations

import os

from google import genai
from google.genai import types

from .llm import Message, ToolCall

DEFAULT_MODEL = "gemini-3.8-flash"


def to_content(m: Message) -> types.Content:
    if m.raw:  # replay as received: Gemini 3 needs its thought signatures back
        return types.Content.model_validate_json(m.raw)
    if m.role == "tool":
        parts = [
            types.Part(function_response=types.FunctionResponse(
                id=r.id, name=r.name, response=r.response))
            for r in m.results
        ]
        return types.Content(role="user", parts=parts)
    parts = [types.Part(text=m.text)] if m.text else []
    parts += [
        types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.args))
        for c in m.tool_calls
    ]
    return types.Content(role=m.role, parts=parts)


def from_content(content: types.Content) -> Message:
    parts = content.parts or []
    return Message(
        role="model",
        text="".join(p.text for p in parts if p.text and not p.thought),
        tool_calls=[
            ToolCall(p.function_call.name, dict(p.function_call.args or {}), p.function_call.id)
            for p in parts if p.function_call
        ],
        raw=content.model_dump_json(exclude_none=True),
    )


class GeminiLLM:
    def __init__(self, model: str | None = None, system: str | None = None):
        self.client = genai.Client()  # reads GEMINI_API_KEY
        self.model = model or os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
        self.system = system

    def generate(self, messages, tools) -> Message:
        declarations = [
            types.FunctionDeclaration(
                name=t.name, description=t.description, parameters_json_schema=t.parameters)
            for t in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=self.system,
            tools=[types.Tool(function_declarations=declarations)] if declarations else None,
        )
        response = self.client.models.generate_content(
            model=self.model, contents=[to_content(m) for m in messages], config=config)
        candidates = response.candidates
        if not candidates or not candidates[0].content or not candidates[0].content.parts:
            raise RuntimeError(f"Gemini returned no content: {response}")
        return from_content(candidates[0].content)
