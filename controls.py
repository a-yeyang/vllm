"""Same-path reload isolation and batch-invariant correctness checks."""
import asyncio
import json
import shutil
import sys
from argparse import Namespace
from pathlib import Path

import aiohttp

from bench import Bench


async def run():
    mode, family, out = sys.argv[1:]
    args = Namespace(out=Path(out), pages=Path("inputs/pages"), url="http://127.0.0.1:18769")
    root = Path("inputs/adapters") / family
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480)) as http:
        b = Bench(http, args)
        async def load(source, inplace):
            path = args.out.resolve() / "runtime-adapter"
            shutil.copytree(root / source, path, dirs_exist_ok=True)
            body = dict(lora_name="reload-test", lora_path=str(path), load_inplace=inplace)
            async with http.post(args.url + "/v1/load_lora_adapter", json=body) as r:
                if r.status != 200:
                    raise RuntimeError((r.status, await r.text()))
        try:
            if mode == "invariant":
                await b.diagnostics()
                planned = [(name, name) for name in ("A","B","base","C","U")]
                expected = [1,0,0,1,1]
            else:
                await load("B", False)
                planned = [("original","reload-test"),("other_text","A"),("reloaded","reload-test"),
                           ("repeat_reloaded","reload-test"),("reference_vision","V"),("connector","C")]
                expected = [1,1,1,0,1,1]
            if family == "internvl":
                keep = [i for i, (_, adapter) in enumerate(planned) if adapter != "C"]
                planned = [planned[i] for i in keep]
                expected = [expected[i] for i in keep]
                if mode == "reload":
                    body = dict(lora_name="connector-control", lora_path=str((root/"C").resolve()))
                    async with http.post(args.url + "/v1/load_lora_adapter", json=body) as r:
                        response = await r.text()
                        (args.out/"connector-load.json").write_text(json.dumps(dict(
                            status=r.status, response=response), indent=2))
                        assert r.status >= 400 and "mlp1.3" in response and "target modules" in response
            await b.reset()
            await b.rpc("probe_start", digest=True)
            rows = {}
            for label, adapter in planned:
                if label == "reloaded":
                    await load("V", True)
                await b.generate(154, adapter, mode, 4, verify=True)
                rows[label] = await b.rpc("probe_read")
            await b.rpc("probe_stop")
            (args.out/"controls.json").write_text(json.dumps(rows, indent=2))
            assert [len(r) for r in rows.values()] == expected, rows
            def digest(label):
                return rows[label][0][0]["sha256"]
            if mode == "reload":
                assert digest("original") == digest("other_text")
                assert digest("original") != digest("reloaded") == digest("reference_vision")
                if family == "qwen":
                    assert digest("connector") != digest("original")
            else:
                diag = json.loads((args.out/"diagnostics.json").read_text())
                for key in ("content","uuid"):
                    group = {r["label"]:r for r in diag if r["mode"]==key}
                    assert not group["repeat"]["calls"]
                    for field in ("token_ids","logprobs"):
                        assert group["repeat"][field] == group["fresh"][field]
                    assert group["prime"]["calls"] == group["fresh"]["calls"]
                if family == "qwen":
                    assert digest("A") != digest("C")
                assert digest("A") == digest("U")
            await b.reset()
            image = (args.pages / b.pages[153]["file"]).resolve().as_uri()
            cached = []
            for name in ("A", "B", "B"):
                payload = dict(model=name, messages=[dict(role="user", content=[
                    dict(type="image_url", image_url=dict(url=image)),
                    dict(type="text", text="Summarize this document.")])],
                    temperature=0, max_tokens=1)
                async with http.post(args.url + "/v1/chat/completions", json=payload) as r:
                    r.raise_for_status()
                    usage = (await r.json())["usage"]
                    cached.append((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            (args.out/"kv-prefix.json").write_text(json.dumps(cached))
            assert cached[:2] == [0,0] and cached[2] > 0, cached
            print("PASS", family, mode)
        finally:
            b.raw.close()


if __name__ == "__main__":
    asyncio.run(run())
