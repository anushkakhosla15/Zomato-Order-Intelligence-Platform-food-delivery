import json
import re
from pathlib import Path
from functools import lru_cache

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from guardrails.input_guard import SUPPORTIVE, check_input
from guardrails.output_guard import sanitize
from app.onnx_encoders import MiniLM

REFUSAL = "I don't have information about that. Please contact support."
CATEGORIES = ("delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account")
INDEX_PATH = Path("chroma_store")
SETTINGS = Path("models/support_settings.json")
PATTERNS = {
    "payment_failure": r"upi|payment|charged|deducted|declined|debited",
    "account": r"log in|otp|phone number|saved address|my account",
    "wrong_item": r"wrong order|missing|different dish|someone else's",
    "food_quality": r"stale|smelled|hair|undercooked|quality|soggy",
    "refund": r"refund|money back|reimbursement",
    "delivery_delay": r"late|wait|reached|delivery time|after an hour",
}

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def classify_ticket(text, prompt):
    matches = [name for name, regex in PATTERNS.items() if re.search(regex, text.lower())]
    result = json.dumps({"category": matches[0] if matches else "delivery_delay"})
    parsed = json.loads(result)
    return parsed["category"] if set(parsed) == {"category"} and parsed["category"] in CATEGORIES else None

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def split_policy(text, size=300):
    if len(text) <= size:
        return [text]
    for separator in ("\n\n", "\n", " "):
        i = text.rfind(separator, 0, size+1)
        if i > 0:
            return [text[:i], *split_policy(text[i+len(separator):], size)]
    return [text[:size], *split_policy(text[size:], size)]

class Retriever:
    def __init__(self, rebuild=False):
        import chromadb
        self.docs = {doc["doc_id"]: doc["text"] for doc in read_json("data/help_center.json")}
        self.ids = list(self.docs)
        self.strings = [f"{id_}: {text}" for id_, text in self.docs.items()]
        try:
            dense = MiniLM("dense")
        except (FileNotFoundError, RuntimeError, OSError):
            dense = None
        try:
            self.reranker = MiniLM("reranker")
        except (FileNotFoundError, RuntimeError, OSError):
            self.reranker = None
        if dense is not None:
            self.embed = dense.embed
            self.dense_name = "Dense MiniLM"
            collection_name = "policies_minilm"
            self.dimension = 384
        else:
            vectorizer = TfidfVectorizer(tokenizer=tokens, token_pattern=None).fit(self.strings)
            self.embed = lambda texts: vectorizer.transform(texts).toarray()
            self.dense_name = "Dense TF-IDF"
            collection_name = "policies_tfidf"
            self.dimension = len(vectorizer.vocabulary_)
        vectors = self.embed(self.strings)
        assert vectors.shape == (len(self.ids), self.dimension)
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-6, rtol=0)
        assert all(len(split_policy(text)) == 1 for text in [*self.strings, *self.docs.values()])
        self.bm25 = BM25Okapi(list(map(tokens, self.strings)))
        if not rebuild and not (INDEX_PATH / "chroma.sqlite3").is_file():
            raise FileNotFoundError("Run scripts/partD_build_index.py first")
        client = chromadb.PersistentClient(path=str(INDEX_PATH))
        if rebuild:
            collection = client.get_or_create_collection(collection_name, configuration={"hnsw": {"space": "cosine"}})
            collection.upsert(ids=self.ids, documents=self.strings, embeddings=vectors.tolist(),
                              metadatas=[{"category": doc.split("-")[1]} for doc in self.ids])
        try:
            self.collection = client.get_collection(collection_name)
        except chromadb.errors.NotFoundError as exc:
            raise FileNotFoundError("Rebuild the index for the active encoder") from exc
        assert self.collection.count() == len(self.ids)

    def dense(self, question, category=None):
        query = self.embed([question])[0]
        if not query.any():
            return []
        assert np.isclose(np.linalg.norm(query), 1, atol=1e-6)
        filters = {"where": {"category": category}} if category else {}
        result = self.collection.query(query_embeddings=[query.tolist()], n_results=10, **filters)
        return sorted(zip(result["ids"][0], [1-float(d) for d in result["distances"][0]]), key=lambda item: (-item[1], item[0]))

    def ranks(self, question):
        dense = [doc for doc, _ in self.dense(question)]
        scores = self.bm25.get_scores(tokens(question))
        bm25 = [self.ids[i] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], self.ids[i])) if scores[i] > 0][:10]
        fusion = {}
        for ranking in (dense, bm25):
            for rank, doc in enumerate(ranking, 1):
                fusion[doc] = fusion.get(doc, 0) + 1/(60+rank)
        hybrid = sorted(fusion, key=lambda doc: (-fusion[doc], doc))[:10]
        if self.reranker is not None and hybrid:
            scores = self.reranker.rank([(question, f"{doc}: {self.docs[doc]}") for doc in hybrid])
            reranked = [doc for _, doc in sorted(zip(scores, hybrid), key=lambda item: (-item[0], item[1]))]
        else:
            reranked = hybrid
        rerank_name = "MiniLM re-ranked" if self.reranker is not None else "Re-ranked fallback"
        return {self.dense_name: dense, "BM25": bm25, "Hybrid": hybrid, rerank_name: reranked}

@lru_cache(maxsize=1)
def retriever():
    return Retriever()

def respond(question, index=None, method=None, threshold=None):
    guard = check_input(question)
    def refuse(message=REFUSAL):
        return {"answer": message, "refused": True, "sources": [], "guardrail_decisions": guard}
    if guard["content_action"] == "supportive":
        return refuse(SUPPORTIVE)
    if guard["injection"] or guard["content_action"] == "block":
        return refuse()
    try:
        index = retriever() if index is None else index
        if method is None or threshold is None:
            settings = read_json(SETTINGS)
            method, threshold = settings["retriever"], settings["threshold"]
    except (FileNotFoundError, ImportError):
        return refuse()
    dense = index.dense(question)
    guard["similarity"] = dense[0][1] if dense else 0.0
    if guard["similarity"] < threshold:
        return refuse()
    ranking = index.ranks(question).get(method, [])
    if not ranking:
        return refuse()
    top = ranking[0]
    prompt = Path("prompts/rag_answer.txt").read_text(encoding="utf-8").format(
        context="\n".join(f"{doc}: {index.docs[doc]}" for doc in ranking[:3]), question=question
    )
    assert index.docs[top] in prompt
    return {"answer": sanitize(index.docs[top]), "refused": False, "sources": [top], "guardrail_decisions": guard}

def answer(question):
    return respond(question)
