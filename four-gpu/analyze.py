"""Summarize completed four-rank runs. All metrics are computed per server start."""
import argparse
import csv
import datetime
import json
import math
import re
import statistics
from pathlib import Path


def q(values,p):
    points=sorted(values)
    a=(len(points)-1)*p
    lo=math.floor(a)
    return points[lo]+(points[math.ceil(a)]-points[lo])*(a-lo)

def read(p):
    return json.loads(p.read_text())

def analyze(root):
    runs=[]
    checks=[]
    reloads=[]
    for d in sorted(root.iterdir()):
        m=re.fullmatch(r'(qwen|internvl)-dp(\d+)tp(\d+)-(base|changed)-(performance|correctness|reload)-(\d+)',d.name)
        if not m or not (d/'completed').exists():continue
        fam,dp,tp,var,mode,order=m.groups()
        ident=dict(family=fam,dp=int(dp),tp=int(tp),variant=var,order=int(order))
        if mode=='reload':
            reloads.append(dict(**ident,assertions=read(d/'checks.json')['assertions']))
            continue
        if mode=='correctness':
            assertions=read(d/'checks.json')['assertions']
            serial=read(d/'serial.json')
            report={}
            for cond in ('same','fresh'):
                group=[r for r in serial if r['condition']==cond]
                assert len(group)==24
                report[cond]={'hits':sum(r['hit'] for r in group),'b_requests':len(group),
                              'ttft_p50':q([r['ttft_ms'] for r in group],.5),
                              'forwards_by_rank':{k:sum(r['per_rank'][k] for r in group) for k in group[0]['per_rank']}}
            checks.append(dict(**ident,assertions=assertions,serial=report))
            continue
        metrics=read(d/'metrics.json')
        traces=[json.loads(t) for t in (d/'requests.jsonl').read_text().splitlines()]
        routes={r['seq']:r for r in map(json.loads,(d/'routes.jsonl').read_text().splitlines())}
        with (d/'gpu.csv').open() as file:
            gpu=list(csv.reader(file))[1:]
        for phase in ('repeat','fresh'):
            rows=[r for r in traces if r['phase']==phase]
            s=metrics[phase]
            assert len(rows)==s['requests']==192 and all(len(r['token_ids'])==32 for r in rows)
            assert len({r['salt'] for r in rows})==192
            assert len({r['page_id'] for r in rows})==(96 if phase=='repeat' else 192)
            for row in rows:
                p=row['page'] if phase=='repeat' or row['adapter']=='A' else row['page']-96
                assert routes[row['seq']]['dp']==p%int(dp)
            assert abs(s['req_s']-192/s['elapsed'])<1e-8
            for k in ['ttft_ms','e2e_ms']:
                for pct in (50,95):
                    assert abs(q([r[k] for r in rows],pct/100)-s[f'{k}_p{pct}'])<1e-6
            # Server writes nvidia-smi timestamps in its timezone. TZ is set to UTC by launch.sh.
            gpu_phase=[]
            for g in gpu:
                try:
                    ts=datetime.datetime.strptime(g[0].strip(),'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc).timestamp()
                    if s['start_unix']<=ts<=s['end_unix']:
                        gpu_phase.append((int(g[1]),int(g[2].strip().split()[0]),float(g[3].strip().split()[0])))
                except (ValueError,IndexError):
                    continue
            dev={str(idx):{'mean_util_pct':statistics.mean(g[2] for g in gpu_phase if g[0]==idx),
                           'peak_mem_MiB':max(g[1] for g in gpu_phase if g[0]==idx)} for idx in sorted({g[0] for g in gpu_phase})}
            # Calibrate each replica using a single cold image. Count an image once across its TP ranks.
            calib=root/f"{fam}-dp{dp}tp{tp}-{var}-correctness-1"/'checks.json'
            encoded={}
            if calib.exists():
                cold=read(calib)
                for replica in range(int(dp)):
                    ref=cold[f'd{replica}-a']['forwards']
                    active=[rank for rank,calls in ref.items() if calls==1]
                    totals=[s['encoded_items_by_rank'][f'{replica}/{rank}'] for rank in active]
                    inactive=[s['encoded_items_by_rank'][f'{replica}/{rank}'] for rank in ref if rank not in active]
                    if totals and len(set(totals))==1 and all(x==0 for x in inactive):
                        encoded[replica]=totals[0]
            rate=1-sum(encoded.values())/len(rows) if len(encoded)==int(dp) else None
            runs.append(dict(**ident,phase=phase,req_s=s['req_s'],ttft_p50=s['ttft_ms_p50'],ttft_p95=s['ttft_ms_p95'],
                             encoder_hit_rate=rate,normalized_encoded_items_by_replica=encoded,
                             e2e_p50=s['e2e_ms_p50'],e2e_p95=s['e2e_ms_p95'],encoder_items=s['encoded_items_by_rank'],gpu=dev))
    groups=[]
    for fam,dp,tp,phase in sorted({(r['family'],r['dp'],r['tp'],r['phase']) for r in runs}):
        series={}
        for var in ('base','changed'):
            subset=[r for r in runs if (r['family'],r['dp'],r['tp'],r['phase'],r['variant'])==(fam,dp,tp,phase,var)]
            if subset:
                series[var]={'starts':len(subset),**{k:statistics.mean(r[k] for r in subset) for k in ('req_s','ttft_p50','ttft_p95','e2e_p50','e2e_p95')}}
                rates=[r['encoder_hit_rate'] for r in subset if r['encoder_hit_rate'] is not None]
                series[var]['encoder_hit_rate']=statistics.mean(rates) if len(rates)==len(subset) else None
                series[var]['throughput_range']=[min(r['req_s'] for r in subset),max(r['req_s'] for r in subset)]
        delta={k:100*(series['changed'][k]/series['base'][k]-1) for k in ('req_s','ttft_p50','ttft_p95','e2e_p50','e2e_p95')} if len(series)==2 else {}
        groups.append(dict(family=fam,dp=dp,tp=tp,phase=phase,versions=series,delta_percent=delta))
    return dict(correctness=checks,reloads=reloads,runs=runs,groups=groups)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('results',type=Path)
    args=parser.parse_args()
    print(json.dumps(analyze(args.results),indent=2))
