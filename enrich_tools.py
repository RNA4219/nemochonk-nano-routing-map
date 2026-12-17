#!/usr/bin/env python3
"""Enrich tools_reasoning domain with real ungated glaive-function-calling-v2 + gsm8k Mistral v15 trajectories."""
import hashlib, json, random, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

CHUNK_LEN = 2048
BOS_ID, EOS_ID = 1, 2
INST_START, INST_END = 3, 4
AVAIL_START, AVAIL_END = 5, 6
TOOL_RES_START, TOOL_RES_END = 7, 8
TOOL_CALLS = 9
SYS_START, SYS_END = 17, 18
ARGS_TOK, CALL_ID_TOK = 32, 33
THINK_START, THINK_END = 34, 35

def fetch_rows(dataset, config, split, offset, length=100):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length})
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "nemochonk-routing-map/1.0"})
    for a in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return [r["row"] for r in json.loads(resp.read().decode("utf-8")).get("rows", [])]
        except Exception:
            if a == 3:
                raise
            time.sleep(2 * (a + 1))
    return []

def main():
    out_dir = Path("/work/corpus")
    tok = MistralTokenizer.from_file("/models/mistralai/NemoChonk-Nano-95B-A7B-Preview/tekken.json")
    inner = tok.instruct_tokenizer.tokenizer
    enc = lambda s: inner.encode(s, bos=False, eos=False)

    glaive = []
    for off in range(0, 400, 100):
        glaive.extend(fetch_rows("glaiveai/glaive-function-calling-v2", "default", "train", off, 100))
    gsm = []
    for off in range(400, 800, 100):
        gsm.extend(fetch_rows("openai/gsm8k", "main", "train", off, 100))

    streams = []
    n_glaive_used = 0
    for r in glaive:
        sys_txt = (r.get("system") or "").strip()
        chat_txt = (r.get("chat") or "").strip()
        if not chat_txt or "FUNCTION" not in (sys_txt + chat_txt).upper() and "functioncall" not in chat_txt.lower():
            continue
        # Wrap tools declaration and chat turns with Mistral v15 control tokens
        seq = [SYS_START] + enc(sys_txt[:1500]) + [SYS_END, AVAIL_START] + enc(sys_txt) + [AVAIL_END]
        for turn in chat_txt.split("USER:"):
            t = turn.strip()
            if not t:
                continue
            if "ASSISTANT:" in t:
                u, a = t.split("ASSISTANT:", 1)
                seq += [INST_START] + enc(u.strip()) + [INST_END]
                if "<functioncall>" in a:
                    pre, rest = a.split("<functioncall>", 1)
                    call_part = rest.split("FUNCTION RESPONSE:")[0].strip()
                    seq += [THINK_START] + enc("Determining the right function call and JSON arguments.") + [THINK_END]
                    seq += [TOOL_CALLS] + enc("function_call") + [CALL_ID_TOK] + enc(f"call_{n_glaive_used:04d}") + [ARGS_TOK] + enc(call_part) + [EOS_ID]
                    if "FUNCTION RESPONSE:" in rest:
                        fresp = rest.split("FUNCTION RESPONSE:", 1)[1].strip()
                        if "ASSISTANT:" in fresp:
                            fr, final_a = fresp.split("ASSISTANT:", 1)
                            seq += [TOOL_RES_START] + enc(fr.strip()) + [TOOL_RES_END] + enc(final_a.strip())
                        else:
                            seq += [TOOL_RES_START] + enc(fresp) + [TOOL_RES_END]
                else:
                    seq += enc(a.strip())
        if len(seq) > 60:
            streams.append(seq)
            n_glaive_used += 1

    for r in gsm:
        q = (r.get("question") or "").strip()
        a = (r.get("answer") or "").strip()
        if not q or not a:
            continue
        parts = a.split("####")
        reasoning = parts[0].strip()
        final_ans = parts[1].strip() if len(parts) > 1 else reasoning
        seq = (
            [SYS_START] + enc("Think step by step inside [THINK] blocks before answering.") + [SYS_END]
            + [INST_START] + enc(q) + [INST_END]
            + [THINK_START] + enc(reasoning) + [THINK_END]
            + enc(f"The final answer is {final_ans}.")
        )
        streams.append(seq)

    random.Random(123).shuffle(streams)
    chunks = []
    buf = [BOS_ID]
    n_chunks = 34
    for s in streams:
        buf.extend(s)
        buf.append(EOS_ID)
        while len(buf) >= CHUNK_LEN:
            c = buf[:CHUNK_LEN]
            c[0] = BOS_ID
            chunks.append(np.array(c, dtype=np.int32))
            buf = [BOS_ID] + buf[CHUNK_LEN:]
            if len(chunks) >= n_chunks:
                break
        if len(chunks) >= n_chunks:
            break
    assert len(chunks) == n_chunks, f"Only {len(chunks)} chunks"
    arr = np.stack(chunks, axis=0)
    np.save(out_dir / "prefill_tools_reasoning.npy", arr, allow_pickle=False)
    fsha = hashlib.sha256((out_dir / "prefill_tools_reasoning.npy").read_bytes()).hexdigest()

    mf = json.loads((out_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    mf["sources"]["tools_reasoning"] = [
        {"dataset": "glaiveai/glaive-function-calling-v2", "config": "default", "split": "train[:400]", "used_docs": n_glaive_used},
        {"dataset": "openai/gsm8k", "config": "main", "split": "train[400:800]", "docs": len(gsm)},
    ]
    mf["domains"]["tools_reasoning"]["sha256"] = fsha
    for entry in mf["prefill_chunks"]:
        if entry["domain"] == "tools_reasoning":
            entry["sha256"] = hashlib.sha256(arr[entry["index"]].tobytes()).hexdigest()
    (out_dir / "corpus_manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Enriched tools_reasoning: {n_glaive_used} glaive tool trajectories + {len(gsm)} gsm8k think traces -> {arr.size:,} tok sha256={fsha[:12]}", flush=True)

if __name__ == "__main__":
    main()
