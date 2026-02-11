import re

def extract_answer(response_text):
    """
    Extract content from <answer> tags in the model response.
    Returns the answer text or None if not found.
    """
    match = re.search(r'<answer>\s*(.*?)\s*</answer>', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_timeline(response_text):
    """
    Extract timeline section for debugging/analysis.
    """
    match = re.search(r'<timeline>\s*(.*?)\s*</timeline>', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def extract_reflection(response_text):
    """
    Extract reflection section to analyze conflict detection.
    """
    match = re.search(r'<reflection>\s*(.*?)\s*</reflection>', response_text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def parse_full_response(response_text):
    """
    Parse all sections from the TISER response.
    Returns dict with reasoning, timeline, reflection, and answer.
    """
    return {
        'answer': extract_answer(response_text),
        'timeline': extract_timeline(response_text),
        'reflection': extract_reflection(response_text),
        'full_response': response_text
    }
