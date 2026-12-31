"""Live demo. Needs GEMINI_API_KEY."""
from minigraph.agent import AgentState, build_agent
from minigraph.gemini import GeminiLLM
from minigraph.llm import Message
from minigraph.tools import tool

from dotenv import load_dotenv
load_dotenv()
NOTES = {
    "checkpointing": "Saving state after each step lets a failed run resume.",
    "idempotency": "An idempotent action is safe to repeat.",
}


@tool
def search_notes(topic: str) -> str:
    """Look up a study note. Topics: checkpointing, idempotency."""
    return NOTES.get(topic.lower(), "no note on that topic")


@tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


agent = build_agent(GeminiLLM(), [search_notes, multiply])
question = "Using my notes, why does checkpointing need idempotency? Also, what is 37 * 41?"
final = agent.run(AgentState([Message("user", question)]))
for message in final.messages:
    for call in message.tool_calls:
        print("tool:", call.name, call.args)
print(final.messages[-1].text)
