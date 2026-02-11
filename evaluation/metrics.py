def normalize_answer(text):
    """Normalize answer for comparison."""
    if text is None:
        return ""
    return text.strip().lower()


def exact_match(prediction, ground_truth):
    """Calculate exact match score."""
    return int(normalize_answer(prediction) == normalize_answer(ground_truth))


def compute_f1(prediction, ground_truth):
    """Calculate token-level F1 score."""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return int(pred_tokens == truth_tokens)
    
    common = set(pred_tokens) & set(truth_tokens)
    num_common = len(common)
    
    if num_common == 0:
        return 0
    
    precision = num_common / len(pred_tokens)
    recall = num_common / len(truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    
    return f1


def evaluate_batch(predictions, ground_truths):
    """
    Evaluate a batch of predictions.
    Returns dict with EM and F1 scores.
    """
    em_scores = []
    f1_scores = []
    
    for pred, truth in zip(predictions, ground_truths):
        em_scores.append(exact_match(pred, truth))
        f1_scores.append(compute_f1(pred, truth))
    
    return {
        'exact_match': sum(em_scores) / len(em_scores) if em_scores else 0,
        'f1': sum(f1_scores) / len(f1_scores) if f1_scores else 0,
        'total': len(predictions)
    }
