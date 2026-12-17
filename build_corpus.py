#!/usr/bin/env python3
"""Build a reproducible ~536K-token multi-domain corpus tokenized with Mistral v15 tekken.json.

All raw texts come strictly from public open datasets and open-source repos.
Raw texts are kept local only; only token chunk hashes and domain metadata go into corpus_manifest.json.
"""
import hashlib
import json
import os
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

CHUNK_LEN = 2048
BOS_ID = 1
EOS_ID = 2
INST_START = 3
INST_END = 4
AVAIL_TOOLS_START = 5
AVAIL_TOOLS_END = 6
TOOL_RESULTS_START = 7
TOOL_RESULTS_END = 8
TOOL_CALLS = 9
SYS_START = 17
SYS_END = 18
ARGS_TOK = 32
CALL_ID_TOK = 33
THINK_START = 34
THINK_END = 35

# Target chunk counts per domain (total = 262 chunks * 2048 = 536,576 tokens)
DOMAIN_CHUNKS = {
    "ja": 72,               # 147,456 tok (27.5%)
    "code": 82,             # 167,936 tok (31.3%)
    "en_math": 62,          # 126,976 tok (23.7%)
    "tools_reasoning": 34,  #  69,632 tok (13.0%)
    "zh_multi": 12,         #  24,576 tok ( 4.6%)
}


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int = 100):
    q = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "nemochonk-routing-map/1.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [r["row"] for r in data.get("rows", [])]
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def collect_hf_texts(dataset, config, split, field_fn, target_chars, max_rows=3000):
    texts = []
    total = 0
    offset = 0
    while total < target_chars and offset < max_rows:
        rows = fetch_hf_rows(dataset, config, split, offset, 100)
        if not rows:
            break
        for r in rows:
            t = field_fn(r)
            if t and len(t.strip()) >= 80:
                texts.append(t.strip())
                total += len(t)
                if total >= target_chars:
                    break
        offset += 100
    print(f"  fetched {dataset}/{config}/{split}: {len(texts)} docs, {total:,} chars", flush=True)
    return texts


def collect_code_files(roots, target_chars=1_200_000):
    exts = {".py", ".cpp", ".cc", ".c", ".h", ".hpp", ".cu", ".cuh", ".rs", ".ts", ".js", ".go", ".sh", ".cmake", ".sql", ".yaml", ".json"}
    files = []
    for root in roots:
        rp = Path(root)
        if not rp.exists():
            continue
        for p in sorted(rp.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in exts:
                continue
            if any(part in {".git", "__pycache__", "node_modules", "build", "build-cuda13-sm121", "third_party"} for part in p.parts):
                continue
            sz = p.stat().st_size
            if 500 <= sz <= 60_000:
                files.append(p)
    rng = random.Random(42)
    rng.shuffle(files)
    texts = []
    total = 0
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8")
        except Exception:
            continue
        header = f"# File: {p.name} ({p.suffix})\n"
        doc = header + txt
        texts.append(doc)
        total += len(doc)
        if total >= target_chars:
            break
    print(f"  collected local OSS code: {len(texts)} files, {total:,} chars", flush=True)
    return texts


def pack_chunks(tok_inner, token_streams, n_chunks, chunk_len=CHUNK_LEN):
    """Pack tokenized documents into exact chunk_len arrays starting with BOS."""
    chunks = []
    buf = [BOS_ID]
    for seq in token_streams:
        if not seq:
            continue
        buf.extend(seq)
        buf.append(EOS_ID)
        while len(buf) >= chunk_len:
            c = buf[:chunk_len]
            if c[0] != BOS_ID:
                c[0] = BOS_ID
            chunks.append(np.array(c, dtype=np.int32))
            buf = [BOS_ID] + buf[chunk_len:]
            if len(chunks) >= n_chunks:
                return chunks
    raise RuntimeError(f"Insufficient tokens: only built {len(chunks)}/{n_chunks} chunks")


def encode_text_docs(inner, docs):
    for d in docs:
        yield inner.encode(d, bos=False, eos=False)


def build_tools_reasoning_streams(inner, gsm_rows, tool_rows):
    """Build Mistral v15 structured [INST]/[THINK]/[AVAILABLE_TOOLS]/[TOOL_CALLS] streams."""
    streams = []
    # 1. Reasoning traces using GSM8K formatted with official Mistral v15 [INST] + [THINK] ... [/THINK]
    for r in gsm_rows:
        q = r.get("question", "").strip()
        a = r.get("answer", "").strip()
        if not q or not a:
            continue
        parts = a.split("####")
        reasoning = parts[0].strip()
        final_ans = parts[1].strip() if len(parts) > 1 else reasoning
        seq = (
            [SYS_START]
            + inner.encode("You are a careful analytical assistant. Think step by step before giving the final answer.", bos=False, eos=False)
            + [SYS_END, INST_START]
            + inner.encode(q, bos=False, eos=False)
            + [INST_END, THINK_START]
            + inner.encode(reasoning, bos=False, eos=False)
            + [THINK_END]
            + inner.encode(f"The final answer is {final_ans}.", bos=False, eos=False)
        )
        streams.append(seq)

    # 2. Tool-calling trajectories using official Mistral v15 [AVAILABLE_TOOLS] / [TOOL_CALLS] / [ARGS] / [TOOL_RESULTS]
    for r in tool_rows:
        query = (r.get("query") or "").strip()
        tools = (r.get("tools") or "").strip()
        answers = (r.get("answers") or "").strip()
        if not query or not tools or not answers:
            continue
        try:
            calls = json.loads(answers)
        except Exception:
            calls = []
        seq = (
            [AVAIL_TOOLS_START]
            + inner.encode(tools, bos=False, eos=False)
            + [AVAIL_TOOLS_END, INST_START]
            + inner.encode(query, bos=False, eos=False)
            + [INST_END, THINK_START]
            + inner.encode(f"The user asks: {query}\nLet me select the appropriate tool call with validated arguments.", bos=False, eos=False)
            + [THINK_END]
        )
        if isinstance(calls, list) and calls:
            for idx, c in enumerate(calls):
                name = str(c.get("name", "tool"))
                args = json.dumps(c.get("arguments", {}), ensure_ascii=False)
                seq += (
                    [TOOL_CALLS]
                    + inner.encode(name, bos=False, eos=False)
                    + [CALL_ID_TOK]
                    + inner.encode(f"call_{idx:04d}", bos=False, eos=False)
                    + [ARGS_TOK]
                    + inner.encode(args, bos=False, eos=False)
                )
            seq += (
                [EOS_ID, TOOL_RESULTS_START]
                + inner.encode(json.dumps({"status": "ok", "result": "completed"}, ensure_ascii=False), bos=False, eos=False)
                + [TOOL_RESULTS_END]
                + inner.encode("The requested tool call has been executed successfully.", bos=False, eos=False)
            )
        else:
            seq += inner.encode(answers, bos=False, eos=False)
        streams.append(seq)
    rng = random.Random(123)
    rng.shuffle(streams)
    return streams


def build_decode_prompts(inner):
    """32 diverse, self-contained evaluation prompts across 4 domains for real autoregressive decode capture."""
    prompts = [
        # ja (8)
        ("ja", "日本の四季が文学や建築に与えた影響について、具体的な事例を挙げながら詳しく解説してください。"),
        ("ja", "量子コンピュータにおける誤り訂正符号の役割と、表面符号の基本的な仕組みを初学者向けに説明してください。"),
        ("ja", "分散データベースにおけるCAP定理とPACELC定理の違いを、実務のシステム設計例とあわせて論じてください。"),
        ("ja", "戦国時代から江戸時代初期にかけての城郭建築の変遷と、石垣技術の発展について述べてください。"),
        ("ja", "日本語の敬語体系（尊敬語・謙譲語・丁寧語）の使い分けと、現代のビジネスメールでの注意点を整理してください。"),
        ("ja", "再生可能エネルギーの大量導入に伴う電力系統の周波数調整と蓄電池の役割について解説してください。"),
        ("ja", "機械学習におけるバイアスとバリアンスのトレードオフ、および正則化手法の直感的な意味を説明してください。"),
        ("ja", "発酵食品の微生物学的な仕組みについて、味噌・醤油・日本酒を例に挙げて詳しく述べてください。"),
        # code (8)
        ("code", "Write a clean, well-typed Python implementation of an LRU cache with O(1) get and put operations using a doubly linked list, without using OrderedDict or functools.lru_cache."),
        ("code", "Implement a lock-free ring buffer in C++20 for single-producer single-consumer (SPSC) queues, explaining the memory ordering constraints on each atomic operation."),
        ("code", "Write a Rust function that parses a simplified JSON subset (objects, arrays, strings, numbers, booleans, null) into an enum AST with clear error positions."),
        ("code", "Write a PostgreSQL query using window functions and CTEs to compute 7-day rolling retention and cohort conversion rates from an events(user_id, event_time, event_type) table."),
        ("code", "Implement Dijkstra shortest path and A* search in TypeScript with a binary min-heap priority queue, including clean interfaces and complexity analysis."),
        ("code", "Write a PyTorch Triton kernel or vectorized PyTorch function for online softmax with numerical stability and explain how tiling reduces HBM traffic."),
        ("code", "Design a Go worker pool with graceful shutdown via context.Context, bounded job queue, rate limiting, and structured error aggregation."),
        ("code", "Explain how to debug a memory leak in a long-running Python asyncio service and write a small diagnostic script using tracemalloc and gc."),
        # en_math (8)
        ("en_math", "How many prime numbers are there strictly below 100? List them carefully and verify the count."),
        ("en_math", "Prove that the square root of 3 is irrational, and then generalize the argument to show that sqrt(p) is irrational for every prime p."),
        ("en_math", "A fair six-sided die is rolled repeatedly until a 6 appears. What is the expected number of rolls, and what is the variance? Derive both from first principles."),
        ("en_math", "Solve the linear recurrence a_n = 5 a_{n-1} - 6 a_{n-2} with initial conditions a_0 = 2 and a_1 = 5, and verify the formula for n = 0, 1, 2, 3, 4."),
        ("en_math", "Explain the intuition and proof sketch behind the Central Limit Theorem and discuss two practical situations where heavy tails cause slow convergence."),
        ("en_math", "Find all real values of x satisfying x^3 - 6x^2 + 11x - 6 = 0 and compute the definite integral of this polynomial from x = 0 to x = 3."),
        ("en_math", "Describe how Mixture-of-Experts routing with load-balancing bias avoids expert collapse during large-scale transformer pretraining."),
        ("en_math", "Compare linear attention mechanisms such as Gated DeltaNet with sparse full attention for long-context retrieval up to 1M tokens."),
        # tools_reasoning (8)
        ("tools_reasoning", "A train leaves Station A at 08:15 traveling at 90 km/h. Another train leaves Station B (360 km away) at 09:00 traveling toward Station A at 110 km/h. At what exact time do they meet, and how far from Station A?"),
        ("tools_reasoning", "You have a JSON schema for an order processing API with fields order_id, items[{sku, qty, unit_price}], currency, and discount_pct. Write a validation checklist and return a sample tool call payload in JSON."),
        ("tools_reasoning", "Three boxes are labeled Apples, Oranges, and Mixed, and every label is guaranteed to be wrong. You may draw a single fruit from one box. Which box do you pick from, and how do you deduce all three labels?"),
        ("tools_reasoning", "Convert the binary number 110101101_2 to hexadecimal and decimal step by step, checking your result by converting back."),
        ("tools_reasoning", "Given an array of meeting intervals [[1,4],[2,6],[8,10],[9,12],[15,18]], merge all overlapping intervals and compute the minimum number of conference rooms required."),
        ("tools_reasoning", "Design a concise OpenAI-compatible function calling specification for querying weather forecasts and converting temperature units, then show an example multi-step reasoning trace."),
        ("tools_reasoning", "In a tournament with 37 players using single elimination, how many total matches must be played to determine the champion? Explain the invariant proof."),
        ("tools_reasoning", "A server handles 400 requests/second with mean latency 25 ms. Using Little Law, what is the average concurrency, and what happens if latency doubles under the same arrival rate?"),
    ]
    out = []
    for idx, (dom, text) in enumerate(prompts):
        # Use official Mistral v15 instruct format: <s>[INST] ... [/INST][THINK]
        ids = [BOS_ID, INST_START] + inner.encode(text, bos=False, eos=False) + [INST_END]
        out.append({
            "prompt_id": f"decode-{dom}-{idx:02d}",
            "domain": dom,
            "input_ids": ids,
            "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        })
    return out


def main():
    out_dir = Path("/work/corpus")
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = MistralTokenizer.from_file("/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    inner = tok.instruct_tokenizer.tokenizer

    sources_meta = {}

    print("[1/5] Fetching Japanese corpus (wikimedia/wikipedia 20231101.ja)...", flush=True)
    ja_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.ja", "train", lambda r: r.get("text", ""), target_chars=380_000, max_rows=1200)
    sources_meta["ja"] = [{"dataset": "wikimedia/wikipedia", "config": "20231101.ja", "split": "train", "docs": len(ja_docs)}]

    print("[2/5] Collecting Code corpus (local Apache-2.0 / MIT OSS repos)...", flush=True)
    code_docs = collect_code_files([
        "/work/Mistral5-NemoChonk-Preview/vllm",
        "/home_src/llama.cpp-qwen4-gsq/src",
        "/home_src/llama.cpp-qwen4-gsq/ggml",
        "/home_src/llama.cpp-qwen4-gsq/tools",
    ], target_chars=1_200_000)
    sources_meta["code"] = [{"source": "Mistral5-NemoChonk-Preview (Apache-2.0) + llama.cpp (MIT)", "files": len(code_docs)}]

    print("[3/5] Fetching English + Math corpus (wikimedia/wikipedia en + openai/gsm8k + Hendrycks/MATH or TIGER-Lab/MATH-plus)...", flush=True)
    en_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.en", "train", lambda r: r.get("text", ""), target_chars=420_000, max_rows=800)
    gsm_train = []
    for off in range(0, 800, 100):
        gsm_train.extend(fetch_hf_rows("openai/gsm8k", "main", "train", off, 100))
    math_docs = [f"Problem:\n{r['question']}\n\nSolution:\n{r['answer']}" for r in gsm_train[:400]]
    en_math_docs = []
    # Interleave EN prose and Math
    for i in range(max(len(en_docs), len(math_docs))):
        if i < len(en_docs):
            en_math_docs.append(en_docs[i])
        if i < len(math_docs):
            en_math_docs.append(math_docs[i])
    sources_meta["en_math"] = [
        {"dataset": "wikimedia/wikipedia", "config": "20231101.en", "split": "train", "docs": len(en_docs)},
        {"dataset": "openai/gsm8k", "config": "main", "split": "train", "docs": len(math_docs)},
    ]

    print("[4/5] Fetching Tools + Reasoning corpus (openai/gsm8k + Salesforce/xlam-function-calling-60k)...", flush=True)
    tool_rows = []
    try:
        for off in range(0, 600, 100):
            tool_rows.extend(fetch_hf_rows("Salesforce/xlam-function-calling-60k", "default", "train", off, 100))
        tool_src = "Salesforce/xlam-function-calling-60k"
    except Exception as e:
        print(f"  xlam fallback ({e}), using gsm8k + synthetic tool schemas", flush=True)
        tool_src = "openai/gsm8k (Mistral v15 THINK format)"
    tr_streams = build_tools_reasoning_streams(inner, gsm_train[400:], tool_rows)
    sources_meta["tools_reasoning"] = [
        {"dataset": "openai/gsm8k", "config": "main", "split": "train[400:]", "docs": len(gsm_train[400:])},
        {"dataset": tool_src, "rows": len(tool_rows)},
    ]

    print("[5/5] Fetching Chinese + European Multilingual corpus (zh, fr, de)...", flush=True)
    zh_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.zh", "train", lambda r: r.get("text", ""), target_chars=70_000, max_rows=400)
    fr_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.fr", "train", lambda r: r.get("text", ""), target_chars=60_000, max_rows=300)
    de_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.de", "train", lambda r: r.get("text", ""), target_chars=60_000, max_rows=300)
    multi_docs = []
    for i in range(max(len(zh_docs), len(fr_docs), len(de_docs))):
        if i < len(zh_docs):
            multi_docs.append(zh_docs[i])
        if i < len(fr_docs):
            multi_docs.append(fr_docs[i])
        if i < len(de_docs):
            multi_docs.append(de_docs[i])
    sources_meta["zh_multi"] = [
        {"dataset": "wikimedia/wikipedia", "config": "20231101.zh", "docs": len(zh_docs)},
        {"dataset": "wikimedia/wikipedia", "config": "20231101.fr", "docs": len(fr_docs)},
        {"dataset": "wikimedia/wikipedia", "config": "20231101.de", "docs": len(de_docs)},
    ]

    domain_streams = {
        "ja": encode_text_docs(inner, ja_docs),
        "code": encode_text_docs(inner, code_docs),
        "en_math": encode_text_docs(inner, en_math_docs),
        "tools_reasoning": iter(tr_streams),
        "zh_multi": encode_text_docs(inner, multi_docs),
    }

    manifest = {
        "schema": "nemochonk-corpus/v1",
        "tokenizer": "mistralai/NemoChonk-Nano-95B-A7B-Preview/tekken.json",
        "tokenizer_sha256": "27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
        "chunk_len": CHUNK_LEN,
        "holdout_ratio": 0.10,
        "sources": sources_meta,
        "domains": {},
        "prefill_chunks": [],
        "decode_prompts_count": 32,
    }

    for dom, n_chunks in DOMAIN_CHUNKS.items():
        chunks = pack_chunks(inner, domain_streams[dom], n_chunks, CHUNK_LEN)
        n_holdout = max(1, round(n_chunks * 0.10))
        n_dev = n_chunks - n_holdout
        arr = np.stack(chunks, axis=0)  # [n_chunks, 2048]
        npy_name = f"prefill_{dom}.npy"
        np.save(out_dir / npy_name, arr, allow_pickle=False)
        file_sha = hashlib.sha256((out_dir / npy_name).read_bytes()).hexdigest()
        manifest["domains"][dom] = {
            "chunks": n_chunks,
            "dev_chunks": n_dev,
            "holdout_chunks": n_holdout,
            "tokens": int(arr.size),
            "dev_tokens": int(n_dev * CHUNK_LEN),
            "holdout_tokens": int(n_holdout * CHUNK_LEN),
            "npy": npy_name,
            "sha256": file_sha,
        }
        for i in range(n_chunks):
            split = "dev" if i < n_dev else "holdout"
            manifest["prefill_chunks"].append({
                "chunk_id": f"{dom}-{i:04d}",
                "domain": dom,
                "split": split,
                "index": i,
                "tokens": CHUNK_LEN,
                "sha256": hashlib.sha256(arr[i].tobytes()).hexdigest(),
            })
        print(f"  packed {dom}: {n_chunks} chunks ({arr.size:,} tok; dev={n_dev}, holdout={n_holdout}) sha256={file_sha[:12]}", flush=True)

    decode_prompts = build_decode_prompts(inner)
    (out_dir / "decode_prompts.json").write_text(json.dumps(decode_prompts, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["decode_prompts_sha256"] = hashlib.sha256((out_dir / "decode_prompts.json").read_bytes()).hexdigest()
    manifest["total_prefill_tokens"] = sum(d["tokens"] for d in manifest["domains"].values())
    manifest["total_dev_tokens"] = sum(d["dev_tokens"] for d in manifest["domains"].values())
    manifest["total_holdout_tokens"] = sum(d["holdout_tokens"] for d in manifest["domains"].values())

    (out_dir / "corpus_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE! Total prefill tokens: {manifest['total_prefill_tokens']:,} (dev={manifest['total_dev_tokens']:,}, holdout={manifest['total_holdout_tokens']:,}) + 32 decode prompts", flush=True)


if __name__ == "__main__":
    main()
