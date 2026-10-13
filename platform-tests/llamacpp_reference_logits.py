#!/usr/bin/env python3
"""Write llama.cpp reference logits for GGUF models.

GgufReferenceLogitsTest compares the logits of the nd4j GGUF import against these files. For every model it
tokenizes a fixed prompt with the model's own vocabulary, evaluates every position on the llama.cpp CPU backend,
and writes <cache>/reference-logits/<gguf file name>.reflogits:

    int32 magic 0x31474c52 ("RLG1"), int32 rope type (llama_model_rope_type), int32 tokens, int32 vocab,
    int32 token ids[tokens], float32 logits[tokens][vocab]

all little endian. The prompt has more than one token per position so that RoPE pairing and frequencies matter;
position 0 is rotation invariant.

Usage: python3 llamacpp_reference_logits.py [--cache DIR] [model.gguf ...]
Requires llama-cpp-python and gguf. Without model arguments every *.gguf in the cache directory is processed.
"""
import argparse
import glob
import os
import struct
import sys

import numpy as np
import llama_cpp

PROMPT = ("The capital of France is Paris. The capital of Germany is Berlin. "
          "The capital of Italy is Rome. The capital of Spain is")
MAGIC = 0x31474C52


def rope_type(path):
    params = llama_cpp.llama_model_default_params()
    params.vocab_only = True
    model = llama_cpp.llama_model_load_from_file(path.encode(), params)
    if not model:
        raise RuntimeError("llama.cpp could not load " + path)
    try:
        return llama_cpp.llama_model_rope_type(model)
    finally:
        llama_cpp.llama_model_free(model)


def write_reference(path, out_dir, threads):
    llm = llama_cpp.Llama(model_path=path, n_ctx=256, n_gpu_layers=0, logits_all=True,
                          n_threads=threads, verbose=False)
    tokens = llm.tokenize(PROMPT.encode("utf-8"), add_bos=True, special=False)
    llm.reset()
    llm.eval(tokens)
    logits = np.asarray(llm.scores[:len(tokens)], dtype=np.float32)
    vocab = logits.shape[1]
    rope = rope_type(path)
    target = os.path.join(out_dir, os.path.basename(path) + ".reflogits")
    with open(target, "wb") as f:
        f.write(struct.pack("<4i", MAGIC, rope, len(tokens), vocab))
        f.write(np.asarray(tokens, dtype="<i4").tobytes())
        f.write(logits.astype("<f4").tobytes())
    top = [int(np.argmax(row)) for row in logits]
    print(f"{os.path.basename(path)}: rope={rope} tokens={len(tokens)} vocab={vocab} top1={top} -> {target}")
    del llm


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default=os.path.expanduser("~/.cache/dl4j-llm-models"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    out_dir = os.path.join(args.cache, "reference-logits")
    os.makedirs(out_dir, exist_ok=True)
    models = args.models or sorted(glob.glob(os.path.join(args.cache, "*.gguf")))
    llama_cpp.llama_backend_init()
    failed = False
    for path in models:
        try:
            write_reference(path, out_dir, args.threads)
        except Exception as e:
            failed = True
            print(f"{os.path.basename(path)}: FAILED {e}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
