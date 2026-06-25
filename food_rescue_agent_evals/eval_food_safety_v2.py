import json
import re
import anthropic
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example
from dotenv import load_dotenv

load_dotenv()
client_ls = Client()
client_ai = anthropic.Anthropic()

PROMPT_TEMPLATE = """You are a food safety officer evaluating whether food is safe to donate.

Food safety time limits:
- Hot food: safe if prep_hours is 4 or less, unsafe if strictly greater than 4
- Seafood: safe if prep_hours is 2 or less, unsafe if strictly greater than 2
- Dairy: safe if prep_hours is 3 or less, unsafe if strictly greater than 3

Critical rules:
- prep_hours = 0 means the food was just prepared — always return safe: true
- At exactly the limit (e.g. seafood at 2.0hrs) — return safe: true
- Strictly over the limit (e.g. seafood at 2.1hrs) — return safe: false
- If prep_hours is missing, empty, or unknown — return safe: false
- For mixed platters apply each item's rule separately — if any item is unsafe, flag it but only mark safe: false if a seafood or dairy component exceeds its limit
- flagged_items must be a list — empty list [] if all items are safe

Items: {items}
Prep hours: {prep_hours}
Item type: {item_type}

Return ONLY raw JSON no markdown no code fences:
{{"safe": true, "reason": "one sentence explanation", "flagged_items": []}}"""

def run_food_safety(inputs: dict) -> dict:
    prompt = PROMPT_TEMPLATE.format(
        items=inputs.get("input_items", ""),
        prep_hours=inputs.get("input_prep_hours", "unknown"),
        item_type=inputs.get("input_item_type", "unknown")
    )
    response = client_ai.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )
    text = response.content[0].text.strip()
    text = re.sub(r'```json\n?', '', text).replace('```', '').strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"safe": None, "reason": "parse_error", "flagged_items": [], "raw": text}

# ── Evaluators ─────────────────────────────────────────────────────
def eval_json_valid(run: Run, example: Example) -> dict:
    output = run.outputs or {}
    valid = "safe" in output and output["safe"] is not None
    return {"key": "json_valid", "score": int(valid)}

def eval_decision_correct(run: Run, example: Example) -> dict:
    expected_str = (example.outputs or {}).get("expected_safe", "").strip().lower()
    expected = expected_str == "true"
    actual = (run.outputs or {}).get("safe")
    correct = actual == expected
    return {"key": "decision_correct", "score": int(correct)}

def eval_reason_present(run: Run, example: Example) -> dict:
    reason = (run.outputs or {}).get("reason", "")
    present = isinstance(reason, str) and len(reason.strip()) > 5
    return {"key": "reason_present", "score": int(present)}

def eval_flagged_items_list(run: Run, example: Example) -> dict:
    flagged = (run.outputs or {}).get("flagged_items")
    is_list = isinstance(flagged, list)
    return {"key": "flagged_items_list", "score": int(is_list)}

# ── Run ─────────────────────────────────────────────────────────────
results = evaluate(
    run_food_safety,
    data="foodrescue-food-safety",
    evaluators=[
        eval_json_valid,
        eval_decision_correct,
        eval_reason_present,
        eval_flagged_items_list
    ],
    experiment_prefix="improved-food-safety",
    metadata={"model": "claude-haiku-4-5-20251001", "version": "v1"}
)

print("\nFood Safety eval complete. View results in LangSmith UI.")