"""Mini GraphRAG: entity co-occurrence graph over chunks.
Entities = known list matched in text (production would use LLM extraction).
Retrieval: query entities -> 1-hop neighbor entities -> chunks mentioning them,
ranked by neighbor hits; merged after BM25 top hits.
"""
from collections import defaultdict

ENTITIES = ["Transformer","BERT","GPT","GPT-3","BART","DPR","RAG","BM25","Google","OpenAI",
 "Facebook AI Research","Cohere","Vaswani","Jacob Devlin","Sam Altman","Patrick Lewis",
 "Mike Lewis","Vladimir Karpukhin","Aidan Gomez","自注意力","注意力机制","编码器","解码器","重排"]

def entities_in(text):
    return [e for e in ENTITIES if e in text]

class GraphIndex:
    def __init__(self, chunks, entity_map=None):
        self.chunks = chunks
        if entity_map:
            self.chunk_ents = [set(entity_map.get(c["chunk_id"], [])) | set(entities_in(c["text"])) for c in chunks]
            self.all_entities = set().union(*self.chunk_ents) if self.chunk_ents else set()
        else:
            self.chunk_ents = [set(entities_in(c["text"])) for c in chunks]
            self.all_entities = set(ENTITIES)
        self.neighbors = defaultdict(set)
        for ents in self.chunk_ents:
            for a in ents:
                self.neighbors[a] |= (ents - {a})
    def search(self, query, top_k=5):
        qents = {e for e in self.all_entities if e and e in query}
        if not qents: return []
        expanded = set(qents)
        for e in qents: expanded |= self.neighbors.get(e, set())
        scored = []
        for i, ents in enumerate(self.chunk_ents):
            hit = len(ents & expanded)
            if hit: scored.append((self.chunks[i], hit))
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]
