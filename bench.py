"""Paired streaming benchmark for RFC 72069. Run by run.sh."""
import argparse
import asyncio
import json
import statistics
import time
import uuid
from pathlib import Path

import aiohttp


class Bench:
    def __init__(self, session, args):
        self.http = session
        self.args = args
        self.pages = json.loads((args.pages / "manifest.json").read_text())
        self.raw = (args.out / "requests.jsonl").open("w", buffering=1)
        self.seq = 0

    async def rpc(self, method, **kwargs):
        async with self.http.post(self.args.url + "/collective_rpc",
                                  json={"method": method, "kwargs": kwargs}) as r:
            r.raise_for_status()
            return (await r.json())["results"][0]

    async def reset(self):
        for cache in ("encoder", "prefix", "mm"):
            async with self.http.post(self.args.url + f"/reset_{cache}_cache") as r:
                if r.status != 200:
                    raise RuntimeError((r.status, await r.text()))

    async def generate(self, page, adapter, phase, n=32, *, image_id=None, verify=False):
        ident = self.seq
        self.seq += 1
        record = self.pages[page]
        image = {"type": "image_url", "image_url": {"url": (self.args.pages / record["file"]).resolve().as_uri()}}
        if image_id:
            image["uuid"] = image_id
        question = "Extract the main fields." if adapter == "A" else "Summarize this document."
        salt = uuid.uuid5(uuid.NAMESPACE_URL, f"rfc72069/{self.args.out.name}/{ident}").hex
        body = dict(model=adapter, messages=[dict(role="user", content=[image, dict(type="text", text=question)])],
                    max_tokens=n, min_tokens=n, ignore_eos=True, temperature=0, seed=42,
                    stream=True, return_token_ids=True, cache_salt=salt)
        if verify:
            body.update(logprobs=True, top_logprobs=1)
        start = time.perf_counter()
        first = None
        ids, lps = [], []
        done = False
        async with self.http.post(self.args.url + "/v1/chat/completions", json=body) as response:
            if response.status != 200:
                raise RuntimeError((response.status, await response.text()))
            async for line in response.content:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                obj = json.loads(data)
                if "error" in obj:
                    raise RuntimeError(obj["error"])
                for choice in obj.get("choices", []):
                    tokens = choice.get("token_ids") or []
                    if tokens and first is None:
                        first = time.perf_counter()
                    ids.extend(tokens)
                    for item in (choice.get("logprobs") or {}).get("content") or []:
                        lps.append(item["logprob"])
        stop = time.perf_counter()
        if not done or len(ids) != n or first is None or (verify and len(lps) != n):
            raise ValueError((done, len(ids), len(lps), n))
        row = dict(phase=phase, seq=ident, page=page, page_id=record["page_id"], adapter=adapter,
                   image_uuid=image_id, salt=salt, token_ids=ids, logprobs=lps,
                   ttft_ms=1000*(first-start), e2e_ms=1000*(stop-start))
        self.raw.write(json.dumps(row) + "\n")
        return row

    async def diagnostics(self):
        out = []
        for use_uuid in (False, True):
            page = 155 + int(use_uuid)
            key = "document-" + str(page) if use_uuid else None
            await self.reset()
            await self.rpc("probe_start", digest=True)
            for label, adapter in (("prime", "A"), ("repeat", "B"), ("vision", "V"), ("fresh", "B")):
                if label == "fresh":
                    await self.reset()
                row = await self.generate(page, adapter, "diagnostic", 8, image_id=key, verify=True)
                calls = await self.rpc("probe_read")
                out.append(dict(mode="uuid" if use_uuid else "content", label=label,
                                calls=calls, token_ids=row["token_ids"], logprobs=row["logprobs"]))
            await self.rpc("probe_stop")
        (self.args.out / "diagnostics.json").write_text(json.dumps(out, indent=2))

    async def serial(self):
        await self.reset()
        await self.rpc("probe_start")
        encodes = []
        for i in range(24):
            for name, prime, test in (("same", i, i), ("fresh", i+24, i+48)):
                await self.generate(prime, "A", "serial_prime", 1)
                await self.rpc("probe_read")
                await self.generate(test, "B", "serial_"+name, 1)
                calls = await self.rpc("probe_read")
                encodes.append(dict(page=test, condition=name, forwards=len(calls),
                                    encoded_items=sum(map(len, calls))))
        await self.rpc("probe_stop")
        (self.args.out / "encoder-counts.json").write_text(json.dumps(encodes))

    async def paired(self, start, count, phase):
        queue = iter(range(start, start + count))

        async def worker():
            for idx in queue:
                await self.generate(idx, "A", phase)
                await self.generate(idx, "B", phase)

        begin = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(16)))
        return time.perf_counter() - begin

    async def run(self):
        try:
            await self.paired(160, 16, "warmup")
            if self.args.full:
                await self.diagnostics()
                await self.serial()
            await self.reset()
            elapsed = await self.paired(0, 96, "c16")
            (self.args.out / "wall.json").write_text(json.dumps(dict(
                pages=96, requests=192, output_tokens=32, elapsed_s=elapsed, req_s=192/elapsed)))
        finally:
            self.raw.close()


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:18769")
    p.add_argument("--pages", type=Path, default=Path("inputs/pages"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480)) as session:
        await Bench(session, args).run()


if __name__ == "__main__":
    asyncio.run(main())
