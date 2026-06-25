from langsmith import Client
from dotenv import load_dotenv

load_dotenv()
client = Client()

datasets = list(client.list_datasets())
print(f"Found {len(datasets)} datasets:")
for d in datasets:
    print(f"  - {d.name} ({d.example_count} examples)")