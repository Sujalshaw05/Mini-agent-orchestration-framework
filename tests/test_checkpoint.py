import os
import tempfile
import unittest
from unittest.mock import patch

from minigraph.agent import AgentState, build_agent
from minigraph.checkpoint import SQLiteSaver
from minigraph.llm import FakeLLM, Message, ToolCall
from minigraph.tools import tool

calls = []


@tool
def ping() -> str:
    """Record a call."""
    calls.append(1)
    return "pong"


class Crashing(FakeLLM):
    def generate(self, messages, tools):
        if not self.replies:
            raise ConnectionError("network down")
        return super().generate(messages, tools)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.saver = SQLiteSaver(os.path.join(folder.name, "runs.db"))
        calls.clear()

    def test_resume_does_not_repeat_saved_tool_call(self):
        first = Crashing(Message("model", tool_calls=[ToolCall("ping", {})]))
        with self.assertRaises(ConnectionError):
            build_agent(first, [ping], checkpointer=self.saver).run(
                AgentState([Message("user", "go")]), run_id="r")
        second = FakeLLM(Message("model", "done"))
        final = build_agent(second, [ping], checkpointer=self.saver).resume("r")
        self.assertEqual(final.messages[-1].text, "done")
        self.assertEqual(final.messages[1].tool_calls[0].name, "ping")
        self.assertEqual(len(calls), 1)

    def test_retry(self):
        class Flaky(FakeLLM):
            failed = False

            def generate(self, messages, tools):
                if not self.failed:
                    self.failed = True
                    raise TimeoutError
                return super().generate(messages, tools)

        with patch("time.sleep"):
            final = build_agent(Flaky(Message("model", "ok")), [], retries=1).run(AgentState())
        self.assertEqual(final.messages[-1].text, "ok")


if __name__ == "__main__":
    unittest.main()
