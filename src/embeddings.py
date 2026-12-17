import json
from hashlib import sha256

import numpy as np
import onnxruntime as rt
from tokenizers import Tokenizer

from src.collect import download
from src.common import CACHE

MODELS = {
    "embedding": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        "model_quint8_avx2.onnx",
        128,
    ),
}


def encode(kind, texts):
    model, commit, file, limit = MODELS[kind]
    key = sha256(json.dumps([texts, commit, file, limit, 8]).encode()).hexdigest()
    cache = CACHE / (key + ".npz")
    if not cache.exists():
        folder = CACHE / model.split("/")[1]
        folder.mkdir(exist_ok=True)
        base = f"https://huggingface.co/{model}/resolve/{commit}/"
        tok = Tokenizer.from_file(
            str(download(base + "tokenizer.json", folder / "tokenizer.json"))
        )
        pad = (
            tok.token_to_id("<pad>")
            if kind == "embedding"
            else tok.token_to_id("[PAD]")
        )
        tok.enable_padding(pad_id=pad)
        tok.enable_truncation(max_length=limit)
        opts = rt.SessionOptions()
        opts.intra_op_num_threads = 4
        session = rt.InferenceSession(
            str(download(base + "onnx/" + file, folder / file)),
            opts,
            providers=["CPUExecutionProvider"],
        )
        arrays = []
        cut = []
        for start in range(0, len(texts), 8):
            batch = tok.encode_batch(texts[start : start + 8])
            cut.extend(bool(x.overflowing) for x in batch)
            ids = np.array([x.ids for x in batch], dtype=np.int64)
            mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
            y = session.run(
                None,
                {
                    "input_ids": ids,
                    "attention_mask": mask,
                    "token_type_ids": np.zeros_like(ids),
                },
            )[0]
            if y.ndim == 3:
                y = (y * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            arrays.append(y)
        np.savez(cache, vectors=np.vstack(arrays), cut=cut)
    result = np.load(cache)
    return result["vectors"], result["cut"]
