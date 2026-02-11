import json

def load_jsonl(file_path):
    """Load JSONL file where each line is a JSON object."""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def load_tiser_dataset(file_path, max_samples=None):
    """
    Load TISER dataset from JSONL format.
    Returns list of dicts with question, answer, context fields.
    """
    data = load_jsonl(file_path)
    
    if max_samples:
        data = data[:max_samples]
    
    processed = []
    for item in data:
        # Extract context from the prompt field
        context = extract_context_from_prompt(item['prompt'])
        
        processed.append({
            'question_id': item['question_id'],
            'question': item['question'],
            'answer': item['answer'],
            'context': context,
            'dataset_name': item['dataset_name']
        })
    
    return processed


def extract_context_from_prompt(prompt_text):
    """Extract the temporal context from the prompt."""
    lines = prompt_text.split('\n')
    
    for i, line in enumerate(lines):
        if 'Temporal context:' in line:
            # Get everything after "Temporal context:"
            context_start = i
            context_lines = []
            for j in range(context_start, len(lines)):
                if lines[j].strip().startswith('Temporal context:'):
                    context_lines.append(lines[j].replace('Temporal context:', '').strip())
                elif lines[j].strip() and not lines[j].strip().startswith('###'):
                    context_lines.append(lines[j].strip())
                else:
                    break
            return ' '.join(context_lines)
    
    return ""
