"""Multi-hop eval: answer requires 2 docs; measure both-in-TopK for BM25 vs BM25+Graph."""
import json
from app.ingest import build_index
from app.retrieval import BM25
from graphrag.graph import GraphIndex

# (question, docA, docB) - second doc often shares no keywords with question
CASES = [
 ("Transformer 论文第一作者还提出了什么注意力形式？", "08-transformer-origin.md", "11-attention.md"),
 ("BERT 的发布公司还提出了什么架构？", "09-bert.md", "08-transformer-origin.md"),
 ("GPT-3 的发布公司的联合创始人是谁？", "10-gpt.md", "10-gpt.md"),
 ("RAG 的生成器最初基于的模型结合了哪两种结构？", "12-rag-origin.md", "13-bart.md"),
 ("RAG 的检索器超过了什么传统方法？", "12-rag-origin.md", "14-dpr.md"),
 ("Cohere 的联合创始人参与提出了什么架构？", "15-cohere.md", "08-transformer-origin.md"),
 ("Patrick Lewis 后来加入的公司提供什么 RAG 服务？", "12-rag-origin.md", "15-cohere.md"),
 ("BART 的作者所在机构还提出了什么检索方法？", "13-bart.md", "14-dpr.md"),
 ("Alpaca 基于的模型由哪家公司发布？", "17-alpaca.md", "16-llama.md"),
 ("Meta 首席 AI 科学家和谁共同获得图灵奖？", "18-lecun.md", "19-hinton.md"),
 ("Hinton 的学生中谁参与创办了 OpenAI？", "19-hinton.md", "20-sutskever.md"),
 ("AlexNet 的作者中谁后来离开 OpenAI 创办新公司？", "21-alexnet.md", "20-sutskever.md"),
 ("LangChain 的同类框架创始人是谁？", "23-langchain.md", "24-llamaindex.md"),
 ("Chroma 属于哪类数据库，还有哪些代表产品？", "26-chroma.md", "25-vector-db.md"),
 ("BGE 的发布机构和重排模型有什么关系？", "28-bge.md", "27-embedding-models.md"),
 ("LoRA 常用于微调哪个开源模型系列？", "29-finetune-lora.md", "16-llama.md"),
 ("QLoRA 结合了哪两种技术？", "30-quantization.md", "29-finetune-lora.md"),
 ("RAGAS 评估的是什么系统？", "22-ragas.md", "01-rag-intro.md"),
]

def fuse(bm25, graph, q):
    scores = {}
    for rank, (d, _) in enumerate(bm25.search(q, top_k=10)):
        scores[d["chunk_id"]] = scores.get(d["chunk_id"], 0) + 1 / (60 + rank)
    for rank, (d, _) in enumerate(graph.search(q, top_k=10)):
        scores[d["chunk_id"]] = scores.get(d["chunk_id"], 0) + 1 / (60 + rank)
    by_id = {c["chunk_id"]: c for c in bm25.docs} if hasattr(bm25, "docs") else {}
    if not by_id:
        from app.ingest import build_index
        by_id = {c["chunk_id"]: c for c in build_index()}
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:5]
    return [(by_id[cid], sc) for cid, sc in ranked]
def docs_of(hits): return [d["doc_id"] for d, _ in hits]
def main():
    chunks = build_index(); bm25 = BM25(chunks)
    from graphrag.extract_entities import extract_all
    graph = GraphIndex(chunks, extract_all(chunks))
    for name, fn in [("BM25", lambda q: bm25.search(q, top_k=5)),
                     ("Graph", lambda q: graph.search(q, top_k=5)),
                     ("BM25+Graph融合", lambda q: fuse(bm25, graph, q))]:
        both3 = both5 = 0
        for q, a, b in CASES:
            ds = docs_of(fn(q))
            need = {a, b}
            both3 += need <= set(ds[:3]); both5 += need <= set(ds[:5])
        print(f"{name}: both-in-Top3 {both3}/{len(CASES)}  both-in-Top5 {both5}/{len(CASES)}")
if __name__ == "__main__": main()
