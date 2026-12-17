#!/usr/bin/env python3
"""Convert a saved, non-streaming vLLM response to phase-separated .npy files."""
import argparse, base64, io, json
from pathlib import Path
import numpy as np

def unpack(response, layer_ids, skip=0):
    choice, = response["choices"]
    u = response["usage"]
    p, n = u["prompt_tokens"], u["completion_tokens"]
    if any(type(x) is not int for x in (p,n,skip)) or not 0 <= skip < p or n < 1:
        raise ValueError("expected valid prompt/completion counts and prompt_start")
    if not layer_ids or len(set(layer_ids)) != len(layer_ids) or min(layer_ids)<0:
        raise ValueError("invalid real MoE layer IDs")
    blob = base64.b64decode(choice["routed_experts"], validate=True)
    a = np.load(io.BytesIO(blob), allow_pickle=False)
    if not isinstance(a,np.ndarray) or a.shape != (p+n-1-skip,len(layer_ids),10):
        raise ValueError("unexpected routing shape: verify compact MoE layers, usage counts, and prompt_start")
    if a.dtype.kind not in "iu" or a.min()<0 or a.max()>=512:
        raise ValueError("expected logical expert IDs in 0–511, not padded or physical IDs")
    ordered=np.sort(a,axis=2)
    if np.any(ordered[:,:,1:]==ordered[:,:,:-1]):
        raise ValueError("duplicate expert IDs in a top-k decision; capturer may be invalid")
    cut=p-skip
    return {"prefill":a[:cut], "decode":a[cut:]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("response", type=Path);p.add_argument("out", type=Path)
    p.add_argument("--layer-ids", required=True, help="comma-separated true MoE layers in output order")
    p.add_argument("--prompt-start", type=int, default=0)
    a=p.parse_args()
    phases=unpack(json.loads(a.response.read_text(encoding="utf-8")),[int(x) for x in a.layer_ids.split(",")],a.prompt_start)
    a.out.mkdir()
    for name, rows in phases.items():
        if len(rows): np.save(a.out/f"{name}.npy",rows,allow_pickle=False)
        print(f"{name}: {len(rows)} observed tokens")
if __name__=="__main__": main()
