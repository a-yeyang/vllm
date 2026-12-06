"""Recompute the RFC metrics from completed HTTP request traces."""
import argparse
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def results(root):
    summary = {}
    for model in ("qwen", "internvl"):
        data = {}
        for idx, variant in enumerate(("base", "changed", "changed", "base"), 1):
            path = root / f"{model}-{variant}-{idx}"
            rows = [json.loads(line) for line in (path/"requests.jsonl").read_text().splitlines()]
            c16 = [r for r in rows if r["phase"] == "c16"]
            assert len(c16) == 192 and len({r["salt"] for r in c16}) == 192
            assert all(len(r["token_ids"]) == 32 for r in c16)
            assert {(r["page"], r["adapter"]) for r in c16} == {
                (i, adapter) for i in range(96) for adapter in ("A", "B")
            }
            record = dict(req_s=192/read(path/"wall.json")["elapsed_s"])
            for metric in ("ttft_ms", "e2e_ms"):
                record[metric] = statistics.median(r[metric] for r in c16)
            series = data.setdefault(variant, {"c16_runs": []})
            series["c16_runs"].append(record)
            if idx <= 2:
                counts = read(path/"encoder-counts.json")
                serial = {}
                for cond in ("same", "fresh"):
                    samples = [r for r in rows if r["phase"] == "serial_"+cond]
                    entries = [r for r in counts if r["condition"] == cond]
                    assert len(samples) == len(entries) == 24
                    serial[cond] = dict(ttft_ms=statistics.median(r["ttft_ms"] for r in samples),
                                        encoder_forwards=sum(r["forwards"] for r in entries))
                series["serial"] = serial
                diagnostics = read(path/"diagnostics.json")
                audit = {}
                for mode in ("uuid","content"):
                    groups = {r["label"]:r for r in diagnostics if r["mode"] == mode}
                    a,b,v,f = (groups[k] for k in ("prime","repeat","vision","fresh"))
                    def digest(row):
                        return row["calls"][0][0]["sha256"]
                    audit[mode] = dict(
                        language_embeddings_equal=digest(a)==digest(f),
                        vision_embedding_changed=digest(a)!=digest(v),
                        repeat_forwards=len(b["calls"]), fresh_forwards=len(f["calls"]),
                        vision_forwards=len(v["calls"]),
                        tokens_equal=b["token_ids"]==f["token_ids"],
                        logprobs_equal=b["logprobs"]==f["logprobs"])
                series["diagnostics"] = audit
        for series in data.values():
            runs = series["c16_runs"]
            series["c16_mean"] = {k:statistics.mean(r[k] for r in runs) for k in runs[0]}
        data["change_pct"] = {k:100*(data["changed"]["c16_mean"][k]/v-1)
                              for k,v in data["base"]["c16_mean"].items()}
        summary[model] = data
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    args = p.parse_args()
    print(json.dumps(results(args.results), indent=2))
