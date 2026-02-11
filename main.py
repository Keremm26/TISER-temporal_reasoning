import os
from dotenv import load_dotenv
from openai import OpenAI
from prompts.tiser_prompts import build_tiser_xt_prompt, build_baseline_tiser_prompt
from prompts.conflict_detection import ConflictDetector
from rag.retriever import simulate_multidoc_from_single
from parser.xml_parser import extract_answer, parse_full_response
from evaluation.metrics import evaluate_batch
from utils.data_loader import load_tiser_dataset

load_dotenv()

class TISER_XT:
    def __init__(self, api_key=None, model="gpt-4o-mini", use_few_shot=True):
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model
        self.conflict_detector = ConflictDetector()
        self.use_few_shot = use_few_shot
        
    def run_inference(self, question, contexts_with_sources, use_conflict_detection=True):
        """
        Run TISER-XT inference on a question with multiple contexts.
        """
        if use_conflict_detection:
            conflicts = self.conflict_detector.detect_conflicts(contexts_with_sources)
            if conflicts:
                print(f"Found {len(conflicts)} conflict(s)")
        
        prompt = build_tiser_xt_prompt(question, contexts_with_sources, use_few_shot=self.use_few_shot)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a temporal reasoning assistant using the TISER framework."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=1024
        )
        
        return response.choices[0].message.content
    
    def run_baseline(self, question, context):
        """Run baseline TISER (single document)."""
        prompt = build_baseline_tiser_prompt(question, context, use_few_shot=self.use_few_shot)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a temporal reasoning assistant using the TISER framework."},
                {"role": "user", "content": prompt}
            ],
            temperature=0,
            max_tokens=1024
        )
        
        return response.choices[0].message.content

def run_evaluation(dataset_path, num_samples=50, use_multidoc=False, use_few_shot=True):
    """
    Run evaluation on the TISER dataset.
    """
    print(f"Loading dataset from {dataset_path}...")
    print(f"Few-shot learning: {'ENABLED' if use_few_shot else 'DISABLED'}")
    data = load_tiser_dataset(dataset_path, max_samples=num_samples)
    
    model = TISER_XT(use_few_shot=use_few_shot)
    predictions = []
    ground_truths = []
    
    for i, item in enumerate(data):
        print(f"\nProcessing {i+1}/{len(data)}: {item['question_id']}")
        
        if use_multidoc:
            # Simulate multi-document scenario
            doc_variants = simulate_multidoc_from_single(item['context'], num_variants=3)
            contexts = [(j+1, doc) for j, doc in enumerate(doc_variants)]
            response = model.run_inference(item['question'], contexts)
        else:
            # Baseline single document
            response = model.run_baseline(item['question'], item['context'])
        
        pred = extract_answer(response)
        predictions.append(pred)
        ground_truths.append(item['answer'])
        
        print(f"Predicted: {pred}")
        print(f"Expected: {item['answer']}")
    
    results = evaluate_batch(predictions, ground_truths)
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Exact Match: {results['exact_match']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    print(f"Total Samples: {results['total']}")
    
    return results


def demo_single_example():
    """Demo with a single example to show the full output."""
    model = TISER_XT()
    
    question = "How long did Kyle Anderson study in London College?"
    context = "(Kyle Anderson studied in London College) starts at 1982. (Kyle Anderson studied in London College) ends at 1984."
    
    print("BASELINE (Single Document):")
    print("-" * 50)
    baseline_response = model.run_baseline(question, context)
    print(baseline_response)
    
    print("\n\nTISER-XT (Multi-Document with Conflict):")
    print("-" * 50)
    
    # Create conflicting documents
    contexts = [
        (1, "(Kyle Anderson studied in London College) starts at 1982. (Kyle Anderson studied in London College) ends at 1984."),
        (2, "(Kyle Anderson studied in London College) starts at 1983. (Kyle Anderson studied in London College) ends at 1985."),
    ]
    
    xt_response = model.run_inference(question, contexts)
    print(xt_response)
    
    parsed = parse_full_response(xt_response)
    print("\n\nExtracted Answer:", parsed['answer'])
    print("\nReflection Section:")
    print(parsed['reflection'])


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo_single_example()
    else:
        # Run evaluation on test set
        test_path = "TISER_test.json"
        if os.path.exists(test_path):
            print("\n" + "="*50)
            print("RUNNING WITH FEW-SHOT LEARNING")
            print("="*50)
            run_evaluation(test_path, num_samples=100, use_multidoc=True, use_few_shot=True)
        else:
            print(f"Test file not found: {test_path}")
            print("Run with 'python main.py demo' to see a single example.")
