from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

class MiniLM:
    def __init__(self, encoder):
        folder = Path("encoder_cache") / encoder
        path = folder / "onnx/model_quint8_avx2.onnx"
        if not path.is_file() or not (folder / "tokenizer.json").is_file():
            raise FileNotFoundError(f"Encoder cache is missing {encoder}")
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def inference(self, sequences):
        encoded = self.tokenizer.encode_batch(sequences)
        fields = {
            "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
            "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
            "token_type_ids": np.array([item.type_ids for item in encoded], dtype=np.int64),
        }
        outputs = self.session.run(None, {item.name: fields[item.name] for item in self.session.get_inputs()})
        return outputs[0], fields["attention_mask"]

    def embed(self, sequences):
        token_vectors, attention = self.inference(sequences)
        weights = attention[..., None]
        means = (token_vectors * weights).sum(axis=1) / weights.sum(axis=1)
        return means / np.linalg.norm(means, axis=1, keepdims=True)

    def rank(self, pairs):
        logits, _ = self.inference(pairs)
        return logits[:, 0]
