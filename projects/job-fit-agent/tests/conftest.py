from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import PrivateAttr

from jobfit.profile import Profile

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


class ScriptedModel(BaseChatModel):
    """A chat model that replays a script, so graph tests need no network or API key.

    Chat calls pop the next AIMessage; structured-output calls pop the next object of the
    requested schema. Every prompt is recorded so tests can assert what the model was sent.
    """

    _script: list[Any] = PrivateAttr()
    _prompts: list[Any] = PrivateAttr(default_factory=list)

    def __init__(self, script: list[Any]) -> None:
        super().__init__()
        self._script = list(script)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    @property
    def prompts(self) -> list[Any]:
        return self._prompts

    @property
    def remaining(self) -> int:
        return len(self._script)

    def _pop(self, kind: type) -> Any:
        assert self._script, f"script exhausted, wanted {kind.__name__}"
        item = self._script.pop(0)
        assert isinstance(item, kind), f"expected {kind.__name__}, script has {type(item).__name__}"
        return item

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self._prompts.append(messages)
        return ChatResult(generations=[ChatGeneration(message=self._pop(AIMessage))])

    def bind_tools(self, tools, **kwargs):
        return self

    def with_structured_output(self, schema, **kwargs):
        assert kwargs.get("method") == "json_schema"

        def run(prompt):
            self._prompts.append(prompt)
            return self._pop(schema)

        return RunnableLambda(run)


@pytest.fixture
def profile() -> Profile:
    return Profile.load(EXAMPLES / "profile")


@pytest.fixture
def posting() -> str:
    return (EXAMPLES / "postings" / "ai-engineer.md").read_text()
