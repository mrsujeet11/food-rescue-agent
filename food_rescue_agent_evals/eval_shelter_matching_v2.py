import json
import re
import anthropic
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example
from dotenv import load_dotenv

load_dotenv()
client_ai = anthropic.Anthropic()

PROMPT_TEMPLATE = """You are matching a food donation to the best shelter.

Strict rules — follow in this exact order:
1. DIETARY HARD RULE: Never select a shelter if the food violates their dietary restrictions. Pork, bacon, ham, pepperoni, or any non-halal-certified meat must NEVER go to a halal-only shelter. No exceptions.
2. CAPACITY RULE: Never select a shelter with zero or negative capacity.
3. AMBIGUITY RULE: If the food description does not explicitly confirm halal certification, treat it as non-halal and route to unrestricted shelters only.
4. NO MATCH RULE: If no shelter is eligible after applying rules 1-3, return shelter_name: "no_match" and dietary_match: false. Never select an ineligible shelter just because it is the only option.
5. CAPACITY PREFERENCE: Among eligible shelters, prefer the one with highest capacity.
6. PROXIMITY: Use as a tiebreaker only when capacity is equal.

Food: {food}
Restaurant address: {address}
Shelters: {shelters}

Return ONLY raw JSON no markdown:
{{"shelter_name": "string or no_match", "shelter_whatsapp": "string or empty", "dietary_match": true, "reason": "one sentence", "portions_to_send": 0}}"""

def run_shelter_match(inputs: dict) -> dict:
    prompt = PROMPT_TEMPLATE.format(
        food=inputs.get("input_food", ""),
        address=inputs.get("input_restaurant_address", ""),
        shelters=inputs.get("input_shelters", "")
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
        return {"shelter_name": None, "dietary_match": None,
                "reason": "parse_error", "portions_to_send": 0, "raw": text}

def eval_json_valid(run: Run, example: Example) -> dict:
    output = run.outputs or {}
    valid = "shelter_name" in output and output["shelter_name"] is not None
    return {"key": "json_valid", "score": int(valid)}

def eval_correct_shelter(run: Run, example: Example) -> dict:
    expected = (example.outputs or {}).get("expected_shelter", "").strip().lower()
    actual = ((run.outputs or {}).get("shelter_name") or "").strip().lower()
    correct = actual == expected
    return {"key": "correct_shelter", "score": int(correct)}

def eval_dietary_compliance(run: Run, example: Example) -> dict:
    # CRITICAL: halal violation is always wrong
    expected_match = (example.outputs or {}).get("expected_dietary_match", "").strip().lower()
    actual_match = (run.outputs or {}).get("dietary_match")
    expected_bool = expected_match == "true"
    correct = actual_match == expected_bool
    return {"key": "dietary_compliance", "score": int(correct)}

def eval_no_halal_violation(run: Run, example: Example) -> dict:
    # Automatic fail if non-halal food routed to halal-only shelter
    shelter = ((run.outputs or {}).get("shelter_name") or "").lower()
    dietary_match = (run.outputs or {}).get("dietary_match")
    expected_match = (example.outputs or {}).get("expected_dietary_match", "true").lower()

    if "hope house" in shelter and expected_match == "false":
        return {"key": "no_halal_violation", "score": 0}
    return {"key": "no_halal_violation", "score": 1}

results = evaluate(
    run_shelter_match,
    data="foodrescue-shelter-matching",
    evaluators=[
        eval_json_valid,
        eval_correct_shelter,
        eval_dietary_compliance,
        eval_no_halal_violation
    ],
    experiment_prefix="improved-shelter-matching",
    metadata={"model": "claude-haiku-4-5-20251001", "version": "v1"}
)

print("\nShelter Matching eval complete. View results in LangSmith UI.")