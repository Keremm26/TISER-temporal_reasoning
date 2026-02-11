import os
import sys
import json
from datetime import datetime
from main import run_evaluation

print("="*70)
print("TISER-XT FULL EVALUATION - 100 Samples with Few-Shot Learning")
print("="*70)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print()

results = run_evaluation('TISER_test.json', num_samples=100, use_multidoc=True, use_few_shot=True)

# Save results to file
output = {
    "timestamp": datetime.now().isoformat(),
    "num_samples": 100,
    "configuration": {
        "model": "gpt-4o-mini",
        "few_shot": True,
        "multi_document": True,
        "num_variants": 3
    },
    "results": results
}

with open('evaluation_results.json', 'w') as f:
    json.dump(output, f, indent=2)

print("\n" + "="*70)
print("Results saved to: evaluation_results.json")
print("="*70)
