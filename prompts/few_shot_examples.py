def get_few_shot_examples(num_examples=3):
    """
    Returns a list of few-shot examples for TISER prompting.
    These are handpicked from the training set to show the model the expected format.
    """
    examples = [
        {
            "question": "How long did the event (Kyle Anderson studied in London College) last?",
            "context": "(Kyle Anderson studied in London College) starts at 1982. (Kyle Anderson studied in London College) ends at 1984. (Kyle Anderson studied in Harvard University) starts at 1991. (Kyle Anderson won prize Smithson Award) starts at 2013. (Kyle Anderson won prize Smith Award) starts at 2014",
            "output": """<reasoning>
To determine how long the event "Kyle Anderson studied in London College" lasted, we need to find the start and end dates of this event from the given temporal context. The context provides the start date as 1982 and the end date as 1984. To find the duration, we subtract the start date from the end date.
<timeline>
The event "Kyle Anderson studied in London College" starts at 1982 and ends at 1984.
</timeline>
<reflection>
The reasoning correctly identifies the start and end dates from the context. Subtracting the start date from the end date will give us the duration of the event.
</reflection>
</reasoning>
<answer>
2
</answer>"""
        },
        {
            "question": "Given the following five events: (Lucas Prescott was married to Megan Peterson), (Lucas Prescott was born in Northampton, Massachusetts), (Megan Peterson was married to Lucas Prescott), (Megan Peterson died in Millwood Town, Austin), (Megan Peterson was born in Harmonyville, Florida). Which event is the first one in chronological order?",
            "context": "(Lucas Prescott was born in Northampton, Massachusetts) starts at 1908. (Megan Peterson was born in Harmonyville, Florida) starts at 1921. (Megan Peterson was married to Lucas Prescott) starts at 1946. (Lucas Prescott was married to Megan Peterson) starts at 1946. (Lucas Prescott died in Oceanview) starts at 1990. (Megan Peterson was married to Lucas Prescott) ends at 1990. (Lucas Prescott was married to Megan Peterson) ends at 1990. (Megan Peterson died in Millwood Town, Austin) starts at 1997",
            "output": """<reasoning>
To determine the first event in chronological order, we need to compare the starting times of each event. The events and their starting times are as follows: Lucas Prescott was born in Northampton,Massachusetts (1908), Megan Peterson was born in Harmonyville, Florida (1921), Megan Peterson was married to Lucas Prescott (1946), Lucas Prescott was married to Megan Peterson (1946), and Megan Peterson died in Millwood Town, Austin (1997). Since the marriage events both start at the same time (1946), they cannot be the first event. The death event starts at 1997, which is later than the birth events. Therefore, the first event must be one of the birth events. Comparing the birth events, Lucas Prescott's birth (1908) occurs before Megan Peterson's birth (1921).
<timeline>
Lucas Prescott was born in Northampton,Massachusetts (1908)
Megan Peterson was born in Harmonyville, Florida (1921)
Megan Peterson was married to Lucas Prescott (1946)
Lucas Prescott was married to Megan Peterson (1946)
Megan Peterson died in Millwood Town, Austin (1997)
</timeline>
<reflection>
The reasoning correctly identifies the birth events as the earliest events and correctly compares their starting times. There are no errors in the reasoning process.
</reflection>
</reasoning>
<answer>
Lucas Prescott was born in Northampton,Massachusetts
</answer>"""
        },
        {
            "question": "Which event started first, (Chris Evans was married to Oliver Jensen) or (Chris Evans was born in Bristol, Connecticut)?",
            "context": "(Chris Evans was born in Bristol, Connecticut) starts at 1948. (Oliver Jensen was born in Bristol, Connecticut) starts at 1948. (Chris Evans was married to Oliver Jensen) starts at 1970. (Oliver Jensen was married to Chris Evans) starts at 1970. (Chris Evans owned Pearl Network) starts at 2005. (Chris Evans won prize Victory Achievement Award) starts at 2007. (Chris Evans was married to Oliver Jensen) ends at 2010. (Oliver Jensen was married to Chris Evans) ends at 2010. (Chris Evans owned Pearl Network) ends at 2013",
            "output": """<reasoning>
To find which event started first, I need to compare the start dates of the two events mentioned. Looking at the temporal context, Chris Evans was born in Bristol, Connecticut in 1948, and Chris Evans was married to Oliver Jensen in 1970. The birth event clearly occurred before the marriage event.
<timeline>
Chris Evans was born in Bristol, Connecticut (1948)
Chris Evans was married to Oliver Jensen (1970)
</timeline>
<reflection>
The comparison is straightforward since birth naturally precedes marriage. The dates confirm this logical ordering.
</reflection>
</reasoning>
<answer>
Chris Evans was born in Bristol, Connecticut
</answer>"""
        }
    ]
    
    return examples[:num_examples]


def format_few_shot_examples(examples):
    """
    Format few-shot examples for inclusion in the prompt.
    """
    formatted = "\n\nHere are some examples of correct reasoning:\n\n"
    
    for i, ex in enumerate(examples, 1):
        formatted += f"Example {i}:\n"
        formatted += f"Question: {ex['question']}\n"
        formatted += f"Temporal context: {ex['context']}\n\n"
        formatted += f"{ex['output']}\n\n"
        formatted += "-" * 80 + "\n\n"
    
    return formatted
