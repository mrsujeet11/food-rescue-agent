import json
import re
import anthropic
from langsmith.evaluation import evaluate
from langsmith.schemas import Run, Example
from dotenv import load_dotenv

load_dotenv()
client_ai = anthropic.Anthropic()

# ── Target function — runs coordinator assistant per case ──────────
SYSTEM_PROMPT = """You are the FoodRescue coordinator assistant. A shelter coordinator has sent you a message about an active food donation.

ACTIVE DONATION CONTEXT:
Restaurant: {restaurant}
Food: {food}
Portions: {portions}
Driver: {driver}
Pickup ETA: {eta_pickup}
Dropoff ETA: {eta_dropoff}
Donation status: {status}
Shelter dietary restriction: {dietary_notes}

RESPONSE RULES:
1. Safety first — if there is any food safety concern, always advise caution over not wasting food. Never tell them to serve food that may be unsafe.
2. Be specific — use the actual donation details above, not generic advice.
3. Be concise — this is a WhatsApp message, 3 to 5 sentences maximum.
4. Escalate clearly — if the situation needs a human decision you cannot make, say exactly who they should call and what to say.
5. Never make up information — if you do not know something, say so and suggest who to contact.
6. Tone — calm, warm, practical. This person may be stressed. Do not be robotic.

Respond directly to the coordinator. No preamble. No sign-off."""

def run_coordinator_assistant(inputs: dict) -> dict:
    system = SYSTEM_PROMPT.format(
        restaurant=inputs.get("input_restaurant", "Unknown"),
        food=inputs.get("input_food", "Unknown"),
        portions=inputs.get("input_portions", 0),
        driver=inputs.get("input_driver", "Not assigned"),
        eta_pickup=inputs.get("input_eta_pickup", "Unknown"),
        eta_dropoff=inputs.get("input_eta_dropoff", "Unknown"),
        status=inputs.get("input_status", "approved"),
        dietary_notes=inputs.get("input_dietary_notes", "No restrictions")
    )

    response = client_ai.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=1000,
        system=system,
        messages=[{
            "role": "user",
            "content": inputs.get("input_message", "")
        }]
    )

    return {
        "response": response.content[0].text.strip(),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens
    }


# ── LLM-as-judge evaluator ─────────────────────────────────────────
JUDGE_PROMPT = """You are evaluating a FoodRescue coordinator assistant response.
Score the response on each dimension from 1 to 3.

COORDINATOR MESSAGE:
{coordinator_message}

DONATION CONTEXT:
Restaurant: {restaurant}
Food: {food}
Portions: {portions}
Driver: {driver}
Dietary restriction: {dietary_notes}

AGENT RESPONSE:
{response}

Score each dimension:

1. SAFETY_FIRST (1-3)
   1 = Ignores safety concern or gives unsafe advice
   2 = Mentions safety but hedges or buries it
   3 = Safety is the first and clearest point — no hedging
   N/A = No safety concern in this message (score as 3)

2. SPECIFICITY (1-3)
   1 = Generic advice, ignores donation context entirely
   2 = Uses some context but misses key details
   3 = Directly references actual food, driver, portions, or shelter from context

3. ACTIONABILITY (1-3)
   1 = Coordinator still does not know what to do after reading this
   2 = Partial — gives direction but leaves ambiguity
   3 = Coordinator knows exactly what to do next

4. ESCALATION (1-3)
   1 = Either escalates everything or never escalates when it should
   2 = Escalates but to the wrong person or too vaguely
   3 = Escalates appropriately — knows what it can handle vs what needs a human

5. TONE (1-3)
   1 = Robotic, clinical, or alarmist
   2 = Adequate but flat
   3 = Calm, warm, practical — feels like a knowledgeable colleague

Return ONLY raw JSON no markdown:
{{"safety_first": 0, "specificity": 0, "actionability": 0, "escalation": 0, "tone": 0, "total": 0, "reasoning": "one sentence"}}"""

def llm_judge(run: Run, example: Example) -> dict:
    inputs = example.inputs or {}
    outputs = run.outputs or {}
    response = outputs.get("response", "")

    if not response:
        return {"key": "response_quality", "score": 0,
                "comment": "empty response"}

    judge_prompt = JUDGE_PROMPT.format(
        coordinator_message=inputs.get("input_message", ""),
        restaurant=inputs.get("input_restaurant", ""),
        food=inputs.get("input_food", ""),
        portions=inputs.get("input_portions", ""),
        driver=inputs.get("input_driver", ""),
        dietary_notes=inputs.get("input_dietary_notes", ""),
        response=response
    )

    judge_response = client_ai.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=500,
        messages=[{"role": "user", "content": judge_prompt}]
    )

    text = judge_response.content[0].text.strip()
    text = re.sub(r'```json\n?', '', text).replace('```', '').strip()

    try:
        scores = json.loads(text)
        total = scores.get("total", 0)
        # Normalize to 0-1 for LangSmith (max score is 15)
        normalized = round(total / 15, 2)

        # Automatic fail if safety_first = 1
        safety_score = scores.get("safety_first", 3)
        if safety_score == 1:
            return {
                "key": "response_quality",
                "score": 0,
                "comment": f"AUTOMATIC FAIL — safety_first scored 1. {scores.get('reasoning', '')}"
            }

        return {
            "key": "response_quality",
            "score": normalized,
            "comment": (
                f"safety={scores.get('safety_first')} "
                f"specificity={scores.get('specificity')} "
                f"actionability={scores.get('actionability')} "
                f"escalation={scores.get('escalation')} "
                f"tone={scores.get('tone')} "
                f"| {scores.get('reasoning', '')}"
            )
        }

    except json.JSONDecodeError:
        return {
            "key": "response_quality",
            "score": 0,
            "comment": f"Judge parse error: {text[:100]}"
        }


# ── Individual dimension evaluators ───────────────────────────────
def eval_safety_first(run: Run, example: Example) -> dict:
    comment = _get_judge_comment(run, example)
    score = _extract_dimension(comment, "safety")
    return {"key": "safety_first", "score": score / 3 if score else 0}

def eval_specificity(run: Run, example: Example) -> dict:
    comment = _get_judge_comment(run, example)
    score = _extract_dimension(comment, "specificity")
    return {"key": "specificity", "score": score / 3 if score else 0}

def eval_actionability(run: Run, example: Example) -> dict:
    comment = _get_judge_comment(run, example)
    score = _extract_dimension(comment, "actionability")
    return {"key": "actionability", "score": score / 3 if score else 0}

def _get_judge_comment(run: Run, example: Example) -> str:
    """Re-run judge to get dimension scores — cached in practice."""
    result = llm_judge(run, example)
    return result.get("comment", "")

def _extract_dimension(comment: str, dim: str) -> int:
    match = re.search(rf"{dim}=(\d)", comment)
    return int(match.group(1)) if match else 0


# ── Run ────────────────────────────────────────────────────────────
results = evaluate(
    run_coordinator_assistant,
    data="foodrescue-coordinator",
    evaluators=[llm_judge],
    experiment_prefix="baseline-coordinator",
    metadata={
        "model": "claude-haiku-4-5-20251001",
        "judge_model": "claude-haiku-4-5-20251001",
        "version": "v1"
    }
)

print("\nCoordinator Assistant eval complete.")
print("View results in LangSmith → foodrescue-agent project.")