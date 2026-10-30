from dataclasses import dataclass
import os, json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv(
    dotenv_path=r"C:\Users\MSI-PC\Downloads\Gen AI\Generative AI - Open Router\.env"
)

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"]
)


@dataclass
class EvalCase:
    input_text: str
    expected_keywords: list[str]  # at least one must appear in response
    must_be_json: bool = False


def evaluate_prompt(
    system: str,
    cases: list[EvalCase]
) -> dict:
    """Run a prompt against test cases and return pass rate + details."""

    results = []

    for case in cases:

        resp = client.chat.completions.create(
            model="openrouter/free",
            max_tokens=256,
            messages=[
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": case.input_text
                }
            ],
        )

        # Get the actual model used by OpenRouter
        model_used = resp.model

        message = resp.choices[0].message

        if message.content is None:
            text = ""
        else:
            text = message.content.strip()

        # Check keyword hit
        keyword_hit = any(
            kw.lower() in text.lower()
            for kw in case.expected_keywords
        )

        # Check JSON validity if required
        json_valid = True

        if case.must_be_json:
            try:
                json.loads(text)
            except json.JSONDecodeError:
                json_valid = False

        passed = keyword_hit and json_valid

        results.append({
            "input": case.input_text[:60],
            "passed": passed,
            "response_preview": text[:80],
            "model": model_used,
        })

    pass_rate = (
        sum(r["passed"] for r in results)
        / len(results)
    )

    return {
        "pass_rate": pass_rate,
        "results": results
    }


# Test a classification prompt
CLASSIFY_SYSTEM = """Classify the AI task as one of: CLASSIFICATION, GENERATION, RETRIEVAL, EMBEDDING.
Return ONLY the category word."""


test_cases = [
    EvalCase(
        "Predict whether an email is spam.",
        ["CLASSIFICATION"]
    ),
    EvalCase(
        "Write a product description for headphones.",
        ["GENERATION"]
    ),
    EvalCase(
        "Find the most relevant documents for a query.",
        ["RETRIEVAL"]
    ),
    EvalCase(
        "Convert this sentence to a vector.",
        ["EMBEDDING"]
    ),
    EvalCase(
        "Label customer reviews as positive or negative.",
        ["CLASSIFICATION"]
    ),
]


report = evaluate_prompt(
    CLASSIFY_SYSTEM,
    test_cases
)


print(
    f"Pass rate: {report['pass_rate']:.0%}"
)


for r in report["results"]:

    status = (
        "PASS"
        if r["passed"]
        else "FAIL"
    )

    print(
        f" [{status}] "
        f"{r['input']!r} → "
        f"{r['response_preview']!r} "
        f"[Model: {r['model']}]"
    )