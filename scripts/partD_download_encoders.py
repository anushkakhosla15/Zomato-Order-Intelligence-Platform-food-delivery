from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import hf_hub_download

MODELS = {
    "dense": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "reranker": ("cross-encoder/ms-marco-MiniLM-L-6-v2", "233902d25c440f23af6f7d6e94d2946bac0bee0a"),
}

def download(item):
    name, (source, revision) = item
    target = Path("encoder_cache") / name
    for filename in ("tokenizer.json", "onnx/model_quint8_avx2.onnx"):
        hf_hub_download(repo_id=source, revision=revision, filename=filename, local_dir=target)
    return f"{name}: {source} downloaded"

if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        for status in pool.map(download, MODELS.items()):
            print(status)
