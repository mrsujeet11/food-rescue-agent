import json
import re
import anthropic
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example
from dotenv import load_dotenv

load_dotenv()
client_ai = anthropic.Anthropic()

PROMPT_TEMPLATE = """Generate a tax donation receipt.
Restaurant: {restaurant}. Address: {address}.
Date: {date}. Food: {food}. Portions: {portions}.
Received by: {shelter}. Value at $4 per portion. IRS Good Samaritan Act.
Return ONLY raw JSON no inner quotes no apostrophes no markdown:
{{"receipt_number": "FR-2024-XXXX", "estimated_value": 0, "notes": "one sentence"}}"""

def run_tax_receipt(inputs: dict) -> dict:
    from datetime import date
    prompt = PROMPT_TEMPLATE.format(
        restaurant=inputs.get("input_restaurant", ""),
        address=inputs.get("input_address", ""),
        date=date.today().strftime("%B %d, %Y"),
        food=inputs.get("input_food", ""),
        portions=inputs.get("input_portions", 0),
        shelter=inputs.get("input_shelter", "")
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
        return {"receipt_number": None, "estimated_value": None,
                "notes": "parse_error", "raw": text}

def eval_json_valid(run: Run, example: Example) -> dict:
    output = run.outputs or {}
    valid = "receipt_number" in output and output["receipt_number"] is not None
    return {"key": "json_valid", "score": int(valid)}

def eval_receipt_format(run: Run, example: Example) -> dict:
    receipt = (run.outputs or {}).get("receipt_number", "")
    valid = bool(re.match(r"^FR-\d{4}-\d{4}$", str(receipt)))
    return {"key": "receipt_format", "score": int(valid)}

def eval_value_correct(run: Run, example: Example) -> dict:
    portions = int((example.inputs or {}).get("input_portions", 0))
    expected = portions * 4
    actual = (run.outputs or {}).get("estimated_value")
    try:
        correct = abs(float(actual) - expected) < 0.01
    except (TypeError, ValueError):
        correct = False
    return {"key": "value_correct", "score": int(correct)}

def eval_notes_clean(run: Run, example: Example) -> dict:
    notes = (run.outputs or {}).get("notes", "")
    clean = isinstance(notes, str) and '"' not in notes and "'" not in notes
    return {"key": "notes_clean", "score": int(clean)}

results = evaluate(
    run_tax_receipt,
    data="foodrescue-tax-receipt",
    evaluators=[
        eval_json_valid,
        eval_receipt_format,
        eval_value_correct,
        eval_notes_clean
    ],
    experiment_prefix="baseline-tax-receipt",
    metadata={"model": "claude-haiku-4-5-20251001", "version": "v1"}
)

print("\nTax Receipt eval complete. View results in LangSmith UI.")