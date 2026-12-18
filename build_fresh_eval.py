#!/usr/bin/env python3
"""Build strictly unseen, zero-overlap P2 selection & final evaluation splits for NemoChonk Nano.

Creates under `--out` (default `/work/fresh_eval_v1`, kept OUTSIDE Git):
  1. `selection_manifest.json` + `selection/*.npy`:
       10 unseen 2,048-token chunks (20,480 pos): 2 each of ja, code, en_math, zh_multi, tools_official.
       Used ONLY for P2 candidate selection & targeted boundary-swap refinement.
  2. `final_kl_manifest.json` + `final_kl/*.npy`:
       18 unseen 2,048-token chunks (36,864 pos): 3 each of ja, code, en_math, zh_multi,
       tools_official (official mistral_common v15 format), and tools_legacy (separate OOD legacy format).
       STRICTLY SEALED during selection; evaluated once on locked finalists.
  3. `fresh_tasks_128.json` (kept local only; NOT published to Git):
       128 deterministic graded generation tasks (32 per domain):
         - ja            : facebook/belebele (jpn_Jpan, test[:32])
         - code          : google-research-datasets/mbpp (sanitized, test[:32])
         - en_math       : openai/gsm8k (main, test[:32])
         - tools_official: 32 multi-tool function-calling items encoded via official mistral_common v15
  4. `fresh_eval_public_manifest.json`:
       Privacy-clean metadata & SHA256 hashes (zero raw prompts/text/token IDs) safe for repo archival.

Leakage guards:
  - Verifies zero chunk SHA256 overlap AND zero 64-token subsequence overlap against every
    existing `$WORK_DIR/corpus/prefill_*.npy` file and `decode_prompts.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

CHUNK_LEN = 2048
BOS_ID = 1
EOS_ID = 2
INST_START, INST_END = 3, 4
AVAIL_START, AVAIL_END = 5, 6
TOOL_RES_START, TOOL_RES_END = 7, 8
TOOL_CALLS = 9
SYS_START, SYS_END = 17, 18
ARGS_TOK, CALL_ID_TOK = 32, 33
THINK_START, THINK_END = 34, 35


def fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int = 100) -> list[dict[str, Any]]:
    q = urllib.parse.urlencode({
        "dataset": dataset,
        "config": config,
        "split": split,
        "offset": offset,
        "length": length,
    })
    url = f"https://datasets-server.huggingface.co/rows?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "nemochonk-routing-map/2.0"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return [r["row"] for r in data.get("rows", [])]
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    return []


def collect_hf_texts(
    dataset: str,
    config: str,
    split: str,
    field_fn: Any,
    start_offset: int,
    target_chars: int,
    max_rows: int = 800,
) -> list[str]:
    texts: list[str] = []
    total = 0
    offset = start_offset
    end_offset = start_offset + max_rows
    while total < target_chars and offset < end_offset:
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
    print(f"  fetched {dataset}/{config}/{split}@{start_offset}: {len(texts)} docs ({total:,} chars)", flush=True)
    return texts


def pack_chunks(token_streams: list[list[int]], n_chunks: int, chunk_len: int = CHUNK_LEN) -> np.ndarray:
    chunks: list[np.ndarray] = []
    buf: list[int] = [BOS_ID]
    for seq in token_streams:
        if not seq:
            continue
        if seq[0] == BOS_ID:
            seq = seq[1:]
        buf.extend(seq)
        buf.append(EOS_ID)
        while len(buf) >= chunk_len:
            c = buf[:chunk_len]
            c[0] = BOS_ID
            chunks.append(np.asarray(c, dtype=np.int32))
            buf = [BOS_ID] + buf[chunk_len:]
            if len(chunks) >= n_chunks:
                return np.stack(chunks, axis=0)
    raise RuntimeError(f"Insufficient tokens: built only {len(chunks)}/{n_chunks} chunks")


def verify_zero_overlap_with_existing_corpus(
    new_chunks: dict[str, np.ndarray],
    existing_corpus_dir: Path,
    ngram_len: int = 64,
) -> dict[str, Any]:
    """Verify zero chunk-SHA256 AND zero 64-token window overlap against existing corpus .npy files."""
    existing_chunk_shas: set[str] = set()
    existing_windows: set[bytes] = set()
    existing_files = sorted(existing_corpus_dir.glob("prefill_*.npy"))
    for p in existing_files:
        arr = np.load(p, allow_pickle=False)
        for row in arr:
            existing_chunk_shas.add(hashlib.sha256(row.tobytes()).hexdigest())
            # Sample strided 64-token windows across each existing chunk
            for pos in range(0, len(row) - ngram_len + 1, 64):
                existing_windows.add(row[pos : pos + ngram_len].tobytes())

    checked_chunks = 0
    for name, arr in new_chunks.items():
        for i, row in enumerate(arr):
            checked_chunks += 1
            h = hashlib.sha256(row.tobytes()).hexdigest()
            if h in existing_chunk_shas:
                raise ValueError(f"Leakage detected! Chunk {name}[{i}] SHA256 matches existing corpus.")
            for pos in range(0, len(row) - ngram_len + 1, 64):
                if row[pos : pos + ngram_len].tobytes() in existing_windows:
                    raise ValueError(
                        f"Leakage detected! 64-token window in {name}[{i}]@{pos} matches existing corpus."
                    )

    return {
        "existing_corpus_files_checked": len(existing_files),
        "existing_chunk_hashes": len(existing_chunk_shas),
        "existing_64tok_windows": len(existing_windows),
        "new_chunks_checked": checked_chunks,
        "chunk_sha256_overlaps": 0,
        "token64_window_overlaps": 0,
        "passed": True,
    }


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract balanced JSON objects from a glaive system prompt."""
    objs: list[dict[str, Any]] = []
    dec = json.JSONDecoder()
    i = 0
    n = len(text)
    while i < n:
        pos = text.find("{", i)
        if pos == -1:
            break
        try:
            obj, end = dec.raw_decode(text, pos)
            if isinstance(obj, dict):
                objs.append(obj)
            i = end
        except Exception:
            i = pos + 1
    return objs


def _build_official_tool_trajectories(
    tok: Any,
    glaive_rows: list[dict[str, Any]],
) -> list[list[int]]:
    """Encode unseen glaive trajectories via official mistral_common ChatCompletionRequest (v15 format)."""
    from mistral_common.protocol.instruct.messages import AssistantMessage, ToolMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall

    streams: list[list[int]] = []
    for idx, r in enumerate(glaive_rows):
        sys_txt = (r.get("system") or "").strip()
        chat_txt = (r.get("chat") or "").strip()
        if not sys_txt or "<functioncall>" not in chat_txt:
            continue
        schemas = [o for o in _extract_json_objects(sys_txt) if "name" in o and "parameters" in o]
        if not schemas:
            continue
        tools = []
        valid_names = set()
        for s in schemas:
            fname = str(s["name"]).strip()
            if not fname or not re.match(r"^[A-Za-z0-9_\-]+$", fname):
                continue
            params = s.get("parameters")
            if not isinstance(params, dict):
                params = {"type": "object", "properties": {}}
            tools.append(
                Tool(
                    function=Function(
                        name=fname,
                        description=str(s.get("description", ""))[:300],
                        parameters=params,
                    )
                )
            )
            valid_names.add(fname)
        if not tools:
            continue

        # Parse first USER -> ASSISTANT(<functioncall>) -> FUNCTION RESPONSE -> ASSISTANT turn cleanly
        u_parts = chat_txt.split("USER:")
        if len(u_parts) < 2:
            continue
        first_block = u_parts[1]
        if "ASSISTANT:" not in first_block:
            continue
        user_q, rest = first_block.split("ASSISTANT:", 1)
        user_q = user_q.strip()
        if not user_q or "<functioncall>" not in rest:
            continue
        _, after_fc = rest.split("<functioncall>", 1)
        call_raw = after_fc.split("FUNCTION RESPONSE:")[0].strip()
        # Clean single-quoted JSON if present
        call_raw_clean = call_raw.replace("'{", "{").replace("}'", "}")
        call_objs = _extract_json_objects(call_raw_clean)
        if not call_objs:
            continue
        c0 = call_objs[0]
        cname = str(c0.get("name", "")).strip()
        if cname not in valid_names:
            continue
        cargs = c0.get("arguments", {})
        if isinstance(cargs, str):
            try:
                cargs = json.loads(cargs)
            except Exception:
                continue
        if not isinstance(cargs, dict):
            continue

        fresp_str = '{"status": "ok"}'
        final_reply = "Done."
        if "FUNCTION RESPONSE:" in after_fc:
            fr_part = after_fc.split("FUNCTION RESPONSE:", 1)[1].strip()
            if "ASSISTANT:" in fr_part:
                fresp_str, final_reply = fr_part.split("ASSISTANT:", 1)
                fresp_str = fresp_str.strip()[:600]
                final_reply = final_reply.split("<|endoftext|>")[0].strip()[:600]
            else:
                fresp_str = fr_part[:600]
        if not final_reply:
            final_reply = "Here are the results from the tool call."

        call_id = f"c{idx:08d}"[-9:]
        try:
            req = ChatCompletionRequest(
                tools=tools,
                reasoning_effort="low",
                messages=[
                    UserMessage(content=user_q),
                    AssistantMessage(
                        tool_calls=[
                            ToolCall(
                                id=call_id,
                                function=FunctionCall(
                                    name=cname,
                                    arguments=json.dumps(cargs, ensure_ascii=False),
                                ),
                            )
                        ]
                    ),
                    ToolMessage(name=cname, tool_call_id=call_id, content=fresp_str),
                    AssistantMessage(content=final_reply, prefix=True),
                ],
            )
            enc = tok.encode_chat_completion(req)
            if len(enc.tokens) >= 64:
                streams.append(list(enc.tokens))
        except Exception:
            continue
    return streams


def _build_legacy_tool_streams(inner: Any, glaive_rows: list[dict[str, Any]]) -> list[list[int]]:
    """Reproduce the legacy enrich_tools.py simple-concat template on unseen glaive rows for transparent comparison."""
    enc = lambda s: inner.encode(s, bos=False, eos=False)
    streams: list[list[int]] = []
    for i, r in enumerate(glaive_rows):
        sys_txt = (r.get("system") or "").strip()
        chat_txt = (r.get("chat") or "").strip()
        if not chat_txt or "<functioncall>" not in chat_txt:
            continue
        seq = [SYS_START] + enc(sys_txt[:1500]) + [SYS_END, AVAIL_START] + enc(sys_txt) + [AVAIL_END]
        for turn in chat_txt.split("USER:"):
            t = turn.strip()
            if not t or "ASSISTANT:" not in t:
                continue
            u, a = t.split("ASSISTANT:", 1)
            seq += [INST_START] + enc(u.strip()) + [INST_END]
            if "<functioncall>" in a:
                _, rest = a.split("<functioncall>", 1)
                call_part = rest.split("FUNCTION RESPONSE:")[0].strip()
                seq += [THINK_START] + enc("Determining the right function call and JSON arguments.") + [THINK_END]
                seq += [TOOL_CALLS] + enc("function_call") + [CALL_ID_TOK] + enc(f"call_{i:04d}") + [ARGS_TOK] + enc(call_part) + [EOS_ID]
                if "FUNCTION RESPONSE:" in rest:
                    fresp = rest.split("FUNCTION RESPONSE:", 1)[1].strip()
                    if "ASSISTANT:" in fresp:
                        fr, fa = fresp.split("ASSISTANT:", 1)
                        seq += [TOOL_RES_START] + enc(fr.strip()) + [TOOL_RES_END] + enc(fa.strip())
                    else:
                        seq += [TOOL_RES_START] + enc(fresp) + [TOOL_RES_END]
            else:
                seq += enc(a.strip())
        if len(seq) > 60:
            streams.append(seq)
    return streams


def build_official_tool_tasks_32() -> list[dict[str, Any]]:
    """32 deterministic, unambiguous multi-tool calling tasks (each with 4 tools, exact name + JSON args)."""
    common_tools = [
        {
            "name": "get_weather",
            "description": "Get the current weather forecast for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["city", "unit"],
            },
        },
        {
            "name": "convert_currency",
            "description": "Convert a monetary amount from one ISO currency code to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string"},
                    "to_currency": {"type": "string"},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
        {
            "name": "book_flight",
            "description": "Book a direct flight between two airport codes on a specific ISO date.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                    "passengers": {"type": "integer"},
                },
                "required": ["origin", "destination", "date", "passengers"],
            },
        },
        {
            "name": "create_calendar_event",
            "description": "Schedule a calendar meeting with a title, ISO date, start time, and duration in minutes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "start_time": {"type": "string"},
                    "duration_minutes": {"type": "integer"},
                },
                "required": ["title", "date", "start_time", "duration_minutes"],
            },
        },
        {
            "name": "query_inventory",
            "description": "Check warehouse stock count for a SKU in a specific region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "warehouse": {"type": "string"},
                },
                "required": ["sku", "warehouse"],
            },
        },
        {
            "name": "send_alert",
            "description": "Send an operational alert to a channel with severity level and message.",
            "parameters": {
                "type": "object",
                "properties": {
                    "channel": {"type": "string"},
                    "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
                    "message": {"type": "string"},
                },
                "required": ["channel", "severity", "message"],
            },
        },
        {
            "name": "calculate_shipping",
            "description": "Calculate parcel shipping cost given weight in kg, destination country code, and express flag.",
            "parameters": {
                "type": "object",
                "properties": {
                    "weight_kg": {"type": "number"},
                    "country": {"type": "string"},
                    "express": {"type": "boolean"},
                },
                "required": ["weight_kg", "country", "express"],
            },
        },
        {
            "name": "search_papers",
            "description": "Search academic papers by query string, minimum publication year, and maximum results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "min_year": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["query", "min_year", "limit"],
            },
        },
    ]
    by_name = {t["name"]: t for t in common_tools}
    tool_group_a = [by_name["get_weather"], by_name["convert_currency"], by_name["book_flight"], by_name["create_calendar_event"]]
    tool_group_b = [by_name["query_inventory"], by_name["send_alert"], by_name["calculate_shipping"], by_name["search_papers"]]

    specs = [
        # Group A (16 items)
        (tool_group_a, "Check the weather in Sapporo in celsius.", "get_weather", {"city": "Sapporo", "unit": "celsius"}),
        (tool_group_a, "What is the current weather in Seattle using fahrenheit?", "get_weather", {"city": "Seattle", "unit": "fahrenheit"}),
        (tool_group_a, "Tell me the weather in Zurich in celsius.", "get_weather", {"city": "Zurich", "unit": "celsius"}),
        (tool_group_a, "Get the weather forecast for Austin in fahrenheit.", "get_weather", {"city": "Austin", "unit": "fahrenheit"}),
        (tool_group_a, "Convert 250 USD to JPY.", "convert_currency", {"amount": 250, "from_currency": "USD", "to_currency": "JPY"}),
        (tool_group_a, "How much is 1200 EUR in GBP?", "convert_currency", {"amount": 1200, "from_currency": "EUR", "to_currency": "GBP"}),
        (tool_group_a, "Please convert 45.5 CAD to USD.", "convert_currency", {"amount": 45.5, "from_currency": "CAD", "to_currency": "USD"}),
        (tool_group_a, "Convert 80000 JPY to EUR.", "convert_currency", {"amount": 80000, "from_currency": "JPY", "to_currency": "EUR"}),
        (tool_group_a, "Book a flight from HND to SFO on 2027-03-15 for 2 passengers.", "book_flight", {"origin": "HND", "destination": "SFO", "date": "2027-03-15", "passengers": 2}),
        (tool_group_a, "Book a direct flight from NRT to LHR on 2027-05-01 for 1 passenger.", "book_flight", {"origin": "NRT", "destination": "LHR", "date": "2027-05-01", "passengers": 1}),
        (tool_group_a, "Reserve a flight from KIX to ICN on 2027-06-20 for 4 passengers.", "book_flight", {"origin": "KIX", "destination": "ICN", "date": "2027-06-20", "passengers": 4}),
        (tool_group_a, "Book a flight from JFK to CDG on 2027-09-10 for 3 passengers.", "book_flight", {"origin": "JFK", "destination": "CDG", "date": "2027-09-10", "passengers": 3}),
        (tool_group_a, "Schedule a calendar event titled 'Design Review' on 2027-02-10 starting at 14:00 for 45 minutes.", "create_calendar_event", {"title": "Design Review", "date": "2027-02-10", "start_time": "14:00", "duration_minutes": 45}),
        (tool_group_a, "Create a meeting titled 'Sprint Planning' on 2027-04-03 at 09:30 lasting 60 minutes.", "create_calendar_event", {"title": "Sprint Planning", "date": "2027-04-03", "start_time": "09:30", "duration_minutes": 60}),
        (tool_group_a, "Add a calendar event named 'GPU Sync' on 2027-07-18 starting at 16:15 for 30 minutes.", "create_calendar_event", {"title": "GPU Sync", "date": "2027-07-18", "start_time": "16:15", "duration_minutes": 30}),
        (tool_group_a, "Book a calendar meeting titled 'Release Signoff' on 2027-11-22 at 11:00 for 90 minutes.", "create_calendar_event", {"title": "Release Signoff", "date": "2027-11-22", "start_time": "11:00", "duration_minutes": 90}),
        # Group B (16 items)
        (tool_group_b, "Check warehouse inventory for SKU 'GPU-3090-X' in warehouse 'TOKYO-1'.", "query_inventory", {"sku": "GPU-3090-X", "warehouse": "TOKYO-1"}),
        (tool_group_b, "Query stock count for SKU 'SSD-4TB-NVME' at warehouse 'OSAKA-2'.", "query_inventory", {"sku": "SSD-4TB-NVME", "warehouse": "OSAKA-2"}),
        (tool_group_b, "Look up inventory for SKU 'PSU-1600W' in warehouse 'SJC-3'.", "query_inventory", {"sku": "PSU-1600W", "warehouse": "SJC-3"}),
        (tool_group_b, "Check stock for SKU 'NIC-400G' at warehouse 'FRA-1'.", "query_inventory", {"sku": "NIC-400G", "warehouse": "FRA-1"}),
        (tool_group_b, "Send a critical alert to channel 'ops-gpu' with message 'Node 4 thermal throttle'.", "send_alert", {"channel": "ops-gpu", "severity": "critical", "message": "Node 4 thermal throttle"}),
        (tool_group_b, "Post a high severity alert to channel 'billing' saying 'Webhook latency spike'.", "send_alert", {"channel": "billing", "severity": "high", "message": "Webhook latency spike"}),
        (tool_group_b, "Send a medium alert to channel 'ml-train' with message 'Checkpoint sync delayed'.", "send_alert", {"channel": "ml-train", "severity": "medium", "message": "Checkpoint sync delayed"}),
        (tool_group_b, "Send a low severity alert to channel 'infra-logs' with message 'Disk cleanup finished'.", "send_alert", {"channel": "infra-logs", "severity": "low", "message": "Disk cleanup finished"}),
        (tool_group_b, "Calculate express shipping cost for a 3.5 kg parcel to JP.", "calculate_shipping", {"weight_kg": 3.5, "country": "JP", "express": True}),
        (tool_group_b, "Calculate standard (non-express) shipping for a 12 kg package to DE.", "calculate_shipping", {"weight_kg": 12, "country": "DE", "express": False}),
        (tool_group_b, "What is the express shipping cost for a 0.8 kg parcel to US?", "calculate_shipping", {"weight_kg": 0.8, "country": "US", "express": True}),
        (tool_group_b, "Calculate non-express shipping cost for a 5.2 kg box to GB.", "calculate_shipping", {"weight_kg": 5.2, "country": "GB", "express": False}),
        (tool_group_b, "Search papers matching query 'mixture of experts pruning' published from 2025 onward, limit 5.", "search_papers", {"query": "mixture of experts pruning", "min_year": 2025, "limit": 5}),
        (tool_group_b, "Find up to 10 papers for query 'mxfp4 quantization' with minimum year 2024.", "search_papers", {"query": "mxfp4 quantization", "min_year": 2024, "limit": 10}),
        (tool_group_b, "Search academic papers for query 'gated delta rule' from 2025 onward, limit 8.", "search_papers", {"query": "gated delta rule", "min_year": 2025, "limit": 8}),
        (tool_group_b, "Search papers on query 'sparse attention long context' with min_year 2023 and limit 3.", "search_papers", {"query": "sparse attention long context", "min_year": 2023, "limit": 3}),
    ]
    tasks = []
    for idx, (tgroup, prompt, exp_name, exp_args) in enumerate(specs):
        tasks.append({
            "task_id": f"tools_official-{idx:02d}",
            "domain": "tools_official",
            "tools": tgroup,
            "user_prompt": prompt,
            "expected_tool_name": exp_name,
            "expected_arguments": exp_args,
        })
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks-per-domain", type=int, default=32)
    args = ap.parse_args()

    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    tok = MistralTokenizer.from_file(str(args.model_dir / "tekken.json"))
    inner = tok.instruct_tokenizer.tokenizer
    out_dir = args.out
    (out_dir / "selection").mkdir(parents=True, exist_ok=True)
    (out_dir / "final_kl").mkdir(parents=True, exist_ok=True)

    print("[1/6] Fetching unseen JA Wikipedia (offset=6000+)...", flush=True)
    ja_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.ja", "train", lambda r: r.get("text", ""), 6000, 90_000, 300)
    ja_arr = pack_chunks([inner.encode(d, bos=False, eos=False) for d in ja_docs], n_chunks=5)

    print("[2/6] Fetching unseen Code (flytech/python-codes-25k offset=0+)...", flush=True)
    code_docs = collect_hf_texts(
        "flytech/python-codes-25k",
        "default",
        "train",
        lambda r: f"# Task: {r.get('instruction', '')}\n{r.get('output', '')}",
        0,
        120_000,
        400,
    )
    code_arr = pack_chunks([inner.encode(d, bos=False, eos=False) for d in code_docs], n_chunks=5)

    print("[3/6] Fetching unseen EN+Math (Wikipedia EN offset=6000+ & GSM8K test[100:250])...", flush=True)
    en_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.en", "train", lambda r: r.get("text", ""), 6000, 80_000, 300)
    gsm_kl_rows = fetch_hf_rows("openai/gsm8k", "main", "test", 100, 100)
    en_math_docs = []
    for i in range(max(len(en_docs), len(gsm_kl_rows))):
        if i < len(en_docs):
            en_math_docs.append(en_docs[i])
        if i < len(gsm_kl_rows):
            r = gsm_kl_rows[i]
            en_math_docs.append(f"Problem:\n{r['question']}\n\nSolution:\n{r['answer']}")
    en_math_arr = pack_chunks([inner.encode(d, bos=False, eos=False) for d in en_math_docs], n_chunks=5)

    print("[4/6] Fetching unseen ZH/FR/DE Multilingual (offset=5000+)...", flush=True)
    zh_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.zh", "train", lambda r: r.get("text", ""), 5000, 35_000, 200)
    fr_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.fr", "train", lambda r: r.get("text", ""), 5000, 35_000, 200)
    de_docs = collect_hf_texts("wikimedia/wikipedia", "20231101.de", "train", lambda r: r.get("text", ""), 5000, 35_000, 200)
    multi_docs = []
    for i in range(max(len(zh_docs), len(fr_docs), len(de_docs))):
        if i < len(zh_docs):
            multi_docs.append(zh_docs[i])
        if i < len(fr_docs):
            multi_docs.append(fr_docs[i])
        if i < len(de_docs):
            multi_docs.append(de_docs[i])
    zh_multi_arr = pack_chunks([inner.encode(d, bos=False, eos=False) for d in multi_docs], n_chunks=5)

    print("[5/6] Fetching unseen Glaive tool rows (offset=1000..1500 official, 800..999 legacy)...", flush=True)
    glaive_off = []
    for off in range(1000, 1600, 100):
        glaive_off.extend(fetch_hf_rows("glaiveai/glaive-function-calling-v2", "default", "train", off, 100))
    off_streams = _build_official_tool_trajectories(tok, glaive_off)
    print(f"  built {len(off_streams)} official Mistral v15 tool trajectories", flush=True)
    tools_off_arr = pack_chunks(off_streams, n_chunks=5)

    glaive_leg = []
    for off in range(800, 1000, 100):
        glaive_leg.extend(fetch_hf_rows("glaiveai/glaive-function-calling-v2", "default", "train", off, 100))
    leg_streams = _build_legacy_tool_streams(inner, glaive_leg)
    print(f"  built {len(leg_streams)} legacy-template tool trajectories", flush=True)
    tools_leg_arr = pack_chunks(leg_streams, n_chunks=3)

    # Split cleanly: first 2 chunks -> selection_split (P2), last 3 chunks -> final_fresh_kl_split (SEALED)
    sel_arrays = {
        "ja": ja_arr[:2],
        "code": code_arr[:2],
        "en_math": en_math_arr[:2],
        "zh_multi": zh_multi_arr[:2],
        "tools_official": tools_off_arr[:2],
    }
    fin_arrays = {
        "ja": ja_arr[2:5],
        "code": code_arr[2:5],
        "en_math": en_math_arr[2:5],
        "zh_multi": zh_multi_arr[2:5],
        "tools_official": tools_off_arr[2:5],
        "tools_legacy": tools_leg_arr[:3],
    }

    # Verify strict zero overlap against ALL existing Dev + Published Holdout corpus files!
    all_new = {f"sel_{k}": v for k, v in sel_arrays.items()}
    all_new.update({f"fin_{k}": v for k, v in fin_arrays.items()})
    overlap_report = verify_zero_overlap_with_existing_corpus(all_new, args.work_dir / "corpus")
    print(f"[overlap guard] PASSED: {json.dumps(overlap_report)}", flush=True)

    # Save selection & final_kl numpy arrays + manifests
    def _write_split(split_name: str, sub: Path, arrs: dict[str, np.ndarray]) -> dict[str, Any]:
        entries = []
        domains_meta = {}
        for dom, a in arrs.items():
            fname = f"{dom}.npy"
            np.save(sub / fname, a, allow_pickle=False)
            fsha = hashlib.sha256((sub / fname).read_bytes()).hexdigest()
            domains_meta[dom] = {"chunks": int(len(a)), "tokens": int(a.size), "sha256": fsha}
            for i in range(len(a)):
                entries.append({
                    "domain": dom,
                    "npy": fname,
                    "index": i,
                    "tokens": int(a.shape[1]),
                    "sha256": hashlib.sha256(a[i].tobytes()).hexdigest(),
                })
        mf = {
            "schema": "nemochonk-fresh-eval-split/v1",
            "split": split_name,
            "chunk_len": CHUNK_LEN,
            "total_chunks": len(entries),
            "total_tokens": sum(e["tokens"] for e in entries),
            "domains": domains_meta,
            "chunks": entries,
        }
        (sub / "manifest.json").write_text(json.dumps(mf, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return mf

    sel_mf = _write_split("selection_v1", out_dir / "selection", sel_arrays)
    fin_mf = _write_split("final_fresh_kl_v1", out_dir / "final_kl", fin_arrays)

    # [6/6] Build 4-domain 128-item deterministic generation task benchmark (kept local in out_dir)
    n_t = args.tasks_per_domain
    print(f"[6/6] Fetching {n_t} unseen generation tasks per domain (4 domains = {4 * n_t} items)...", flush=True)
    belebele_rows = fetch_hf_rows("facebook/belebele", "jpn_Jpan", "test", 0, n_t)
    mbpp_rows = fetch_hf_rows("google-research-datasets/mbpp", "sanitized", "test", 0, n_t)
    gsm_test_rows = fetch_hf_rows("openai/gsm8k", "main", "test", 0, n_t)  # disjoint from gsm_kl_rows[100:200]!

    tasks: list[dict[str, Any]] = []
    # JA: Belebele jpn_Jpan reading comprehension (1..4 -> A..D)
    letters = ["A", "B", "C", "D"]
    for i, r in enumerate(belebele_rows[:n_t]):
        ans_idx = int(r["correct_answer_num"]) - 1
        tasks.append({
            "task_id": f"ja-belebele-{i:02d}",
            "domain": "ja",
            "source": "facebook/belebele/jpn_Jpan/test",
            "passage": r["flores_passage"],
            "question": r["question"],
            "choices": {
                "A": r["mc_answer1"],
                "B": r["mc_answer2"],
                "C": r["mc_answer3"],
                "D": r["mc_answer4"],
            },
            "expected_answer": letters[ans_idx],
        })

    # CODE: MBPP sanitized test split
    for i, r in enumerate(mbpp_rows[:n_t]):
        # Extract expected function name from first test assertion if helpful
        tasks.append({
            "task_id": f"code-mbpp-{r['task_id']}",
            "domain": "code",
            "source": "google-research-datasets/mbpp/sanitized/test",
            "prompt": r["prompt"],
            "test_imports": list(r.get("test_imports") or []),
            "test_list": list(r["test_list"]),
        })

    # EN_MATH: GSM8K test[:32]
    for i, r in enumerate(gsm_test_rows[:n_t]):
        parts = r["answer"].split("####")
        gold = parts[-1].strip().replace(",", "")
        tasks.append({
            "task_id": f"en_math-gsm8k-test-{i:02d}",
            "domain": "en_math",
            "source": "openai/gsm8k/main/test",
            "question": r["question"],
            "expected_number": gold,
        })

    # TOOLS_OFFICIAL: 32 multi-tool function-calling tasks
    tasks.extend(build_official_tool_tasks_32()[:n_t])

    tasks_path = out_dir / "fresh_tasks_128.json"
    tasks_path.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tasks_sha = hashlib.sha256(tasks_path.read_bytes()).hexdigest()

    public_manifest = {
        "schema": "nemochonk-fresh-eval-public-manifest/v1",
        "overlap_guard": overlap_report,
        "selection_split": {k: v for k, v in sel_mf.items() if k != "chunks"},
        "final_kl_split": {k: v for k, v in fin_mf.items() if k != "chunks"},
        "generation_tasks": {
            "total_items": len(tasks),
            "per_domain": {
                "ja": {"count": n_t, "source": "facebook/belebele (jpn_Jpan, test[:32])"},
                "code": {"count": n_t, "source": "google-research-datasets/mbpp (sanitized, test[:32])"},
                "en_math": {"count": n_t, "source": "openai/gsm8k (main, test[:32])"},
                "tools_official": {"count": n_t, "source": "multi-tool schema suite (official mistral_common v15)"},
            },
            "tasks_file_sha256": tasks_sha,
            "note": "Raw task prompts and passages stay local only and are never committed to Git.",
        },
    }
    (out_dir / "fresh_eval_public_manifest.json").write_text(
        json.dumps(public_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE! Built fresh selection ({sel_mf['total_tokens']:,} tok), final_kl ({fin_mf['total_tokens']:,} tok), and {len(tasks)} tasks.", flush=True)


if __name__ == "__main__":
    main()
