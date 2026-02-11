import re
from collections import defaultdict

class ConflictDetector:
    def __init__(self):
        self.temporal_pattern = re.compile(r'\(([^)]+)\)\s+(starts at|ends at)\s+(\d{4})')
        
    def extract_temporal_facts(self, context_text, doc_id):
        """
        Extract temporal facts from a context string.
        Returns list of (event, relation, year, doc_id) tuples.
        """
        facts = []
        matches = self.temporal_pattern.findall(context_text)
        for event, relation, year in matches:
            facts.append((event.strip(), relation, int(year), doc_id))
        return facts
    
    def detect_conflicts(self, contexts_with_sources):
        """
        Compare temporal assertions across documents.
        contexts_with_sources: list of (doc_id, context_text) tuples
        Returns: dict mapping (event, relation) to conflicting values
        """
        event_map = defaultdict(list)
        
        for doc_id, context in contexts_with_sources:
            facts = self.extract_temporal_facts(context, doc_id)
            for event, relation, year, source_doc in facts:
                key = (event, relation)
                event_map[key].append((year, source_doc))
        
        conflicts = {}
        for key, values in event_map.items():
            unique_years = set(year for year, _ in values)
            if len(unique_years) > 1:
                conflicts[key] = values
        
        return conflicts
    
    def format_conflict_report(self, conflicts):
        """
        Format conflicts into a human-readable string for the prompt.
        """
        if not conflicts:
            return "No cross-document conflicts detected."
        
        report = "Cross-document conflicts found:\n"
        for (event, relation), values in conflicts.items():
            report += f"- Event '{event}' ({relation}): "
            sources = [f"{year} [Doc {doc}]" for year, doc in values]
            report += ", ".join(sources) + "\n"
        
        return report.strip()
