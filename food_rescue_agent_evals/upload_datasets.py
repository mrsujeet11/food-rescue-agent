import csv
from langsmith import Client
from dotenv import load_dotenv

load_dotenv()
client = Client()

def upload_dataset(csv_path, dataset_name):
    # Delete existing dataset if re-running
    try:
        existing = client.read_dataset(dataset_name=dataset_name)
        client.delete_dataset(dataset_id=existing.id)
        print(f"Deleted existing: {dataset_name}")
    except:
        pass

    examples = []
    with open(csv_path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            inputs  = {k: v for k, v in row.items() if k.startswith('input_')}
            outputs = {k: v for k, v in row.items() if k.startswith('expected_')}
            metadata = {
                "id": row.get("id"),
                "category": row.get("category"),
                "notes": row.get("notes")
            }
            examples.append({
                "inputs": inputs,
                "outputs": outputs,
                "metadata": metadata
            })

    dataset = client.create_dataset(dataset_name)
    client.create_examples(
        inputs=[e["inputs"] for e in examples],
        outputs=[e["outputs"] for e in examples],
        dataset_id=dataset.id
    )
    print(f"Uploaded {len(examples)} cases → {dataset_name}")

upload_dataset("golden_dataset_food_safety.csv",           "foodrescue-food-safety")
upload_dataset("golden_dataset_shelter_matching.csv",      "foodrescue-shelter-matching")
upload_dataset("golden_dataset_tax_receipt.csv",           "foodrescue-tax-receipt")
upload_dataset("golden_dataset_coordinator_assistant.csv", "foodrescue-coordinator")

print("\nAll datasets uploaded. Check LangSmith UI → Datasets.")