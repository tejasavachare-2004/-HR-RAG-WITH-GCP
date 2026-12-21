from langchain_core.messages import AIMessage, HumanMessage

from hr_assistant.agent import NO_EVIDENCE_ANSWER, create_reliability_agent


class FakeSearchTool:
    def __init__(self, evidence):
        self.evidence = evidence
        self.calls = 0

    def invoke(self, payload, config=None):
        self.calls += 1
        assert payload["question"] == "How many annual leave days are available?"
        return self.evidence


class FakeChatModel:
    def __init__(self, answer):
        self.answer = answer
        self.calls = 0
        self.last_messages = None

    def invoke(self, messages, config=None):
        self.calls += 1
        self.last_messages = messages
        return AIMessage(content=self.answer)


def _run(agent):
    result = agent.invoke(
        {"messages": [HumanMessage(content="How many annual leave days are available?")]},
        config={"configurable": {"thread_id": "test-grounded"}},
    )
    return result["messages"][-1].content


def test_grounded_graph_retrieves_once_and_generates_once_with_citation():
    evidence = (
        "[Source: current_policy.pdf, page: 1]\n"
        "Full-time employees receive 20 days annual leave."
    )
    search = FakeSearchTool(evidence)
    model = FakeChatModel("20 days. Source: current_policy.pdf, Page 1.")
    agent = create_reliability_agent(model, [search])

    answer = _run(agent)

    assert answer == "20 days. Source: current_policy.pdf, Page 1."
    assert search.calls == 1
    assert model.calls == 1
    assert "current_policy.pdf" in str(model.last_messages)
    assert "20 days annual leave" in str(model.last_messages)


def test_grounded_graph_refuses_without_evidence_without_model_call():
    search = FakeSearchTool("NOT_FOUND: no relevant HR policy content matched this question.")
    model = FakeChatModel("This must not be used.")
    agent = create_reliability_agent(model, [search])

    answer = _run(agent)

    assert answer == NO_EVIDENCE_ANSWER
    assert search.calls == 1
    assert model.calls == 0


def test_grounded_graph_passes_conflicting_sources_to_model():
    evidence = (
        "[Source: policy_a.txt, page: 1]\nAnnual leave is 18 days.\n\n"
        "[Source: policy_b.pdf, page: 2]\nAnnual leave is 20 days."
    )
    search = FakeSearchTool(evidence)
    model = FakeChatModel(
        "The documents conflict: policy_a.txt says 18 days; policy_b.pdf says 20 days."
    )
    agent = create_reliability_agent(model, [search])

    answer = _run(agent)

    assert "conflict" in answer
    assert "policy_a.txt" in str(model.last_messages)
    assert "policy_b.pdf" in str(model.last_messages)


def test_grounded_graph_adds_missing_source_and_page_citations():
    evidence = (
        "[Source: current_policy.pdf, page: 3]\n"
        "Employees may work from home with manager approval."
    )
    search = FakeSearchTool(evidence)
    model = FakeChatModel("Employees may work from home with manager approval.")
    agent = create_reliability_agent(model, [search])

    answer = _run(agent)

    assert answer.endswith("Sources: [Source: current_policy.pdf, page: 3]")


def test_grounded_graph_corrects_model_page_and_uses_only_cited_source():
    evidence = (
        "[Source: policy_a.txt, page: 1]\nWork from home requires approval.\n\n"
        "[Source: unrelated.pdf, page: 4]\nA separate policy covers holidays."
    )
    search = FakeSearchTool(evidence)
    model = FakeChatModel("Approval is required (page 8 of [Source: policy_a.txt]).")
    agent = create_reliability_agent(model, [search])

    answer = _run(agent)

    assert "page 1 of [Source: policy_a.txt, page: 1]" in answer
    assert "unrelated.pdf" not in answer
