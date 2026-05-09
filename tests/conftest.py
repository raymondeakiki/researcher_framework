"""
conftest.py — Test configuration and crewai stub

crewai is a heavy package not always available in CI or lightweight envs.
This conftest stubs the minimal crewai API needed for tests so the test suite
can run with just: pip install pydantic requests pytest
"""
import sys
from unittest.mock import MagicMock


def _stub_crewai():
    """Install minimal crewai stubs into sys.modules before any test imports."""
    if "crewai" in sys.modules:
        return  # already installed, use the real thing

    # Minimal Task stub
    class Task:
        def __init__(self, description="", expected_output="", agent=None, context=None):
            self.description = description
            self.expected_output = expected_output
            self.agent = agent
            self.context = context or []
            self.output = None

    # Minimal Agent stub
    class Agent:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    # Minimal BaseTool stub
    class BaseTool:
        name: str = ""
        description: str = ""

        def _run(self, *args, **kwargs):
            raise NotImplementedError

    # Minimal Crew / Process stub
    class Crew:
        def __init__(self, **kwargs):
            pass
        def kickoff(self):
            m = MagicMock()
            m.raw = "mocked report"
            return m

    class Process:
        sequential = "sequential"

    # Build the module hierarchy
    crewai_mod = MagicMock()
    crewai_mod.Task = Task
    crewai_mod.Agent = Agent
    crewai_mod.BaseTool = BaseTool
    crewai_mod.Crew = Crew
    crewai_mod.Process = Process

    crewai_tools_mod = MagicMock()
    crewai_tools_mod.BaseTool = BaseTool

    sys.modules["crewai"] = crewai_mod
    sys.modules["crewai.tools"] = crewai_tools_mod
    sys.modules["crewai_tools"] = MagicMock()


_stub_crewai()
