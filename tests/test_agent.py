import unittest

from minigraph.agent import AgentState, build_agent
from minigraph.llm import FakeLLM, Message, ToolCall
from minigraph.tools import tool


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


def run(call):
    llm = FakeLLM(Message("model", tool_calls=[call]), Message("model", "done"))
    return build_agent(llm, [add]).run(AgentState([Message("user", "go")]))


class AgentTests(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(add.parameters["required"], ["a", "b"])
        self.assertEqual(add.parameters["properties"]["a"], {"type": "integer"})

    def test_tool_runs(self):
        final = run(ToolCall("add", {"a": 2, "b": 3}))
        self.assertEqual(final.messages[2].results[0].response, {"result": 5})
        self.assertEqual(final.messages[-1].text, "done")

    def test_errors_go_back_to_model(self):
        for call in (ToolCall("nope", {}), ToolCall("add", {"a": "2", "b": 3})):
            self.assertIn("error", run(call).messages[2].results[0].response)


class GeminiConversionTests(unittest.TestCase):
    def test_thought_signature_survives(self):
        from google.genai import types
        from minigraph.gemini import from_content, to_content

        original = types.Content(role="model", parts=[types.Part(
            function_call=types.FunctionCall(name="add", args={"a": 1, "b": 2}),
            thought_signature=b"\x00\xffsig")])
        restored = to_content(from_content(original))
        self.assertEqual(restored.parts[0].thought_signature, b"\x00\xffsig")


if __name__ == "__main__":
    unittest.main()
