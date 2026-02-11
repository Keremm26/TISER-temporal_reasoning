def build_tiser_xt_prompt(question, contexts_with_sources, use_few_shot=False):
    """
    Build the TISER-XT prompt with multi-document support.
    contexts_with_sources: list of tuples [(doc_id, context_text), ...]
    use_few_shot: whether to include few-shot examples
    """
    
    # Combine contexts with document labels
    combined_context = ""
    for doc_id, context in contexts_with_sources:
        combined_context += f"[Doc {doc_id}]: {context}\n"
    
    few_shot_section = ""
    if use_few_shot:
        from prompts.few_shot_examples import get_few_shot_examples, format_few_shot_examples
        examples = get_few_shot_examples(num_examples=2)
        few_shot_section = format_few_shot_examples(examples)
    
    prompt = f"""You are an AI assistant that uses a Chain of Thought (CoT) approach with reflection to answer queries. Follow these steps:

Step 1. Reason through the problem step by step within the <reasoning> tags.
Step 2. Given your previous reasoning, identify relevant temporal events in the given context for answering the given question within <timeline> tags. Assume relations in the context are unidirectional.
Step 3. Reflect on your reasoning and the timeline to check for any errors or improvements within the <reflection> tags. **Important**: Check for cross-document conflicts where different sources (e.g., [Doc 1] vs [Doc 2]) provide contradictory temporal information. If conflicts exist, resolve them by considering source reliability or noting the discrepancy.
Step 4. Make any necessary adjustments based on your reflection. If there is additional reasoning required, go back to Step 1 (reason through the problem step-by-step), otherwise move to the next step (Step 5).
Step 5. Provide your final, concise answer within the <answer> tags. If the answer is a number, just output the number nothing else. Otherwise output the entity or event, without any additional comments.

Important: The <reasoning>, <reflection> and <timeline> sections are for your internal reasoning process. All the reflection and the timeline have to be contained inside the thinking section.
Do not use enumerations or lists when writing, use plain text instead such as paragraphs.
The response to the query must be entirely contained within the <answer> tags.

Use the following format for your response:

<reasoning>
[Your step-by-step reasoning goes here. This is your internal thought process.]
<timeline>
[Relevant temporal events for answering the given question. Include source labels like [Doc 1] for each event.]
</timeline>
<reflection>
[Your reflection on your reasoning, checking for errors or improvements. Specifically identify any cross-document temporal conflicts.]
</reflection>
[Any adjustments to your thinking based on your reflection]
</reasoning>
<answer>
[Your final, concise answer to the query.]
</answer>
{few_shot_section}
Now solve this question:

Question: {question}

Temporal context:
{combined_context.strip()}"""

    return prompt


def build_baseline_tiser_prompt(question, context, use_few_shot=False):
    """
    Original TISER prompt for single-document scenarios.
    Kept for baseline comparison.
    use_few_shot: whether to include few-shot examples
    """
    
    few_shot_section = ""
    if use_few_shot:
        from prompts.few_shot_examples import get_few_shot_examples, format_few_shot_examples
        examples = get_few_shot_examples(num_examples=2)
        few_shot_section = format_few_shot_examples(examples)
    
    prompt = f"""You are an AI assistant that uses a Chain of Thought (CoT) approach with reflection to answer queries. Follow these steps:

Step 1. Reason through the problem step by step within the <reasoning> tags.
Step 2. Given your previous reasoning, identify relevant temporal events in the given context for answering the given question within <timeline> tags. Assume relations in the context are unidirectional.
Step 3. Reflect on your reasoning and the timeline to check for any errors or improvements within the <reflection> tags.
Step 4. Make any necessary adjustments based on your reflection. If there is additional reasoning required, go back to Step 1 (reason through the problem step-by-step), otherwise move to the next step (Step 5).
Step 5. Provide your final, concise answer within the <answer> tags. If the answer is a number, just output the number nothing else. Otherwise output the entity or event, without any additional comments.

Important: The <reasoning>, <reflection> and <timeline> sections are for your internal reasoning process. All the reflection and the timeline have to be contained inside the thinking section.
Do not use enumerations or lists when writing, use plain text instead such as paragraphs.
The response to the query must be entirely contained within the <answer> tags.

Use the following format for your response:

<reasoning>
[Your step-by-step reasoning goes here. This is your internal thought process.]
<timeline>
[Relevant temporal events for answering the given question.]
</timeline>
<reflection>
[Your reflection on your reasoning, checking for errors or improvements]
</reflection>
[Any adjustments to your thinking based on your reflection]
</reasoning>
<answer>
[Your final, concise answer to the query.]
</answer>
{few_shot_section}
Now solve this question:

Question: {question}

Temporal context: {context}"""

    return prompt
