"""20 · evaluation - optional local answer-quality helpers."""

from hr_assistant.pipeline import ask_plain


def run_local_smoke(agent) -> list[dict]:
    questions = [
        "What is the annual leave policy?",
        "What is the notice period during probation?",
    ]
    results = []
    for question in questions:
        answer = ask_plain(agent, question)
        results.append({"question": question, "answer": answer})
    return results
