"""Pinned-routing streaming workloads and rank-level checks for vLLM #72069."""
import argparse
import asyncio
import hashlib
import json
import shutil
import time
from pathlib import Path

import aiohttp
import numpy as np

from bench import Bench


class RoutedHTTP:
    def __init__(self, session):
        self.session = session

    def post(self, url, **kwargs):
        if url.endswith("/v1/chat/completions"):
            kwargs["headers"] = {"X-data-parallel-rank": str(ROUTE.get())}
        return self.session.post(url, **kwargs)


from contextvars import ContextVar
ROUTE = ContextVar("dp", default=0)


class Runner:
    def __init__(self, session, args):
        self.args = args
        self.http = session
        self.base = Bench(RoutedHTTP(session), args)
        self.rank_dir = args.out / "ranks"
        self.metrics = {}
        self.checks = {}
        self.route_log = (args.out / "routes.jsonl").open("w", buffering=1)

    async def post(self, path, body):
        async with self.http.post(self.args.url + path, json=body) as r:
            if r.status != 200:
                raise RuntimeError(f"{path} {r.status}: {(await r.text())[:1600]}")
            return await r.json(content_type=None)

    async def rpc(self, name, **kwargs):
        return await self.post("/collective_rpc", {"method": name, "kwargs": kwargs})

    async def snap(self, label):
        await self.rpc("four_snapshot",label=label)
        rows = [json.loads(p.read_text()) for p in sorted(self.rank_dir.glob(f"{label}.*.json"))]
        expected = {(d,t) for d in range(self.args.dp) for t in range(self.args.tp)}
        assert {(r['dp'],r['tp']) for r in rows} == expected, (label,rows)
        return rows

    async def query(self, page, adapter, dp, phase, n=32, verify=False):
        ROUTE.set(dp)
        row = await self.base.generate(page,adapter,phase,n,verify=verify)
        self.route_log.write(json.dumps(dict(seq=row["seq"],dp=dp,page=page,adapter=adapter,phase=phase))+"\n")
        return row

    async def single(self, label, page, adapter, dp):
        row = await self.query(page,adapter,dp,label,4,True)
        ranks=await self.snap(label)
        active={r['dp'] for r in ranks if r['calls']}
        assert active <= {dp}, (label,active,dp)
        val=dict(dp=dp, forwards={str(r['tp']):len(r['calls']) for r in ranks if r['dp']==dp},
                 embeddings=[r['calls'] for r in ranks if r['dp']==dp],
                 tokens=row['token_ids'],logprobs=row['logprobs'])
        self.checks[label]=val
        return val

    def note(self,name,value):
        self.checks.setdefault('assertions',{})[name]=bool(value)

    async def diagnostics(self):
        await self.base.reset()
        await self.rpc("four_begin",digest=True)
        sharing=self.args.variant=='changed' and self.args.dp==1
        try:
            for dp in range(self.args.dp):
                prefix=f"d{dp}-"
                a=await self.single(prefix+'a',200+dp,"A",dp)
                b=await self.single(prefix+'b',200+dp,"B",dp)
                again=await self.single(prefix+'b-again',200+dp,"B",dp)
                v=await self.single(prefix+'v',200+dp,"V",dp)
                fresh=await self.single(prefix+'new',210+dp,"B",dp)
                await self.base.reset()
                forced=await self.single(prefix+'force-b',200+dp,"B",dp)
                self.note(prefix+'cold',any(a['forwards'].values()) and any(fresh['forwards'].values()))
                self.note(prefix+'predicted-sharing',any(b['forwards'].values()) != sharing)
                self.note(prefix+'same-adapter-hit',not any(again['forwards'].values()))
                self.note(prefix+'vision-isolated',any(v['forwards'].values()) and v['embeddings']!=a['embeddings'])
                self.note(prefix+'language-equal',a['embeddings']==forced['embeddings'])
                self.note(prefix+'token-equal',b['tokens']==forced['tokens'])
                self.note(prefix+'logprob-equal',b['logprobs']==forced['logprobs'])
            if self.args.dp>1:
                await self.base.reset()
                first=await self.single('cross-A0',220,'A',0)
                second=await self.single('cross-B1',220,'B',1)
                third=await self.single('cross-B0',220,'B',0)
                self.note('other-replica-cold',any(second['forwards'].values()))
                self.note('replica-outputs-equal',second['tokens']==third['tokens'] and second['logprobs']==third['logprobs'])
                self.note('replica-embeddings-equal',first['embeddings']==second['embeddings'])
        finally:
            await self.rpc("four_end")
            (self.args.out/'checks.json').write_text(json.dumps(self.checks,indent=2))

    async def serial(self):
        await self.base.reset()
        await self.rpc("four_begin", digest=False)
        samples=[]
        try:
            for i in range(24):
                dp=i % self.args.dp
                for condition,first,second in (("same",i,i),("fresh",24+i,48+i)):
                    await self.query(first,'A',dp,"serial-prime",1)
                    await self.snap(f"s{i}-{condition}-a")
                    row=await self.query(second,'B',dp,"serial-"+condition,1)
                    ranks=await self.snap(f"s{i}-{condition}-b")
                    active={r['dp'] for r in ranks if r['calls']}
                    assert active <= {dp}, (condition,dp,active)
                    samples.append(dict(condition=condition,page=second,dp=dp,hit=not bool(active),
                                        ttft_ms=row['ttft_ms'],per_rank={f"{r['dp']}/{r['tp']}":len(r['calls']) for r in ranks}))
        finally:
            await self.rpc("four_end")
            (self.args.out/'serial.json').write_text(json.dumps(samples,indent=2))

    async def reload(self):
        target=self.args.out.resolve()/'replacement'
        async def update(kind, inplace):
            shutil.copytree(Path('inputs/adapters')/self.args.family/kind,target,dirs_exist_ok=True)
            async with self.http.post(self.args.url+'/v1/load_lora_adapter',json={'lora_name':'R','lora_path':str(target),'load_inplace':inplace}) as r:
                if r.status != 200: raise RuntimeError(await r.text())
        await update('B',False)
        await self.base.reset()
        await self.rpc("four_begin",digest=True)
        try:
            for d in range(self.args.dp):
                await self.single(f'old-{d}',221,'R',d)
            await update('V',True)
            for d in range(self.args.dp):
                old=self.checks[f'old-{d}']
                new=await self.single(f'new-{d}',221,'R',d)
                repeat=await self.single(f'again-{d}',221,'R',d)
                ref=await self.single(f'ref-{d}',221,'V',d)
                self.note(f'reload-{d}',any(new['forwards'].values()) and not any(repeat['forwards'].values()) and new['embeddings']==ref['embeddings'] and new['embeddings']!=old['embeddings'])
        finally:
            await self.rpc("four_end")
            (self.args.out/'checks.json').write_text(json.dumps(self.checks,indent=2))

    async def load(self,phase,pairs):
        await self.base.reset()
        await self.rpc('four_begin')
        queue=iter(range(pairs))
        rows=[]
        async def client():
            for i in queue:
                d=i%self.args.dp
                a,b=(230+i,230+i) if phase=='warm' else (i,i if phase=='repeat' else i+96)
                rows.append(await self.query(a,'A',d,phase))
                rows.append(await self.query(b,'B',d,phase))
        wall_start=time.time()
        start=time.perf_counter()
        try:
            await asyncio.gather(*(client() for _ in range(16)))
            seconds=time.perf_counter()-start
            wall_end=time.time()
            ranks=await self.snap(phase)
        finally:
            await self.rpc('four_end')
        counts={f"{r['dp']}/{r['tp']}":sum(map(len,r['calls'])) for r in ranks}
        metrics=dict(requests=len(rows),elapsed=seconds,req_s=len(rows)/seconds,encoded_items_by_rank=counts,
                     start_unix=wall_start,end_unix=wall_end)
        for key in ('ttft_ms','e2e_ms'):
            for pct in (50,95):
                metrics[f'{key}_p{pct}']=float(np.percentile([r[key] for r in rows],pct))
        self.metrics[phase]=metrics
        (self.args.out/'metrics.json').write_text(json.dumps(self.metrics,indent=2))

async def main(args):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=540)) as session:
        r=Runner(session,args)
        try:
            if args.mode=='reload':
                await r.reload()
            elif args.mode=='correctness':
                await r.diagnostics()
                await r.serial()
            else:
                await r.load('warm',16)
                for phase in (('repeat','fresh') if args.order%2 else ('fresh','repeat')):
                    await r.load(phase,96)
        finally:
            r.base.raw.close()
            r.route_log.close()
        if r.checks:
            print(json.dumps(r.checks.get('assertions',{})),flush=True)
        if r.metrics:
            print(json.dumps(r.metrics),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('family','variant','mode'):p.add_argument('--'+k,required=True)
    for k in ('dp','tp','order'):p.add_argument('--'+k,required=True,type=int)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--pages',default=Path('inputs/pages4'),type=Path)
    p.add_argument('--url',default='http://127.0.0.1:18769')
    asyncio.run(main(p.parse_args()))
