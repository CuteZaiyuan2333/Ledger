"""Full-position, full-vocabulary KL continuation of a frozen-base PTE adapter.

Run one replica per GPU with torchrun. The dense teacher shares only the
unchanged source weights; every trainable adapter belongs to the student.
The run always has an explicit token or step budget and supports exact resume.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.attention import sdpa_kernel, SDPBackend

from . import _accel
from .data.stream import PackedStream
from .data.replay import ReplayStream, position_weights
from .data.finite import single_pass_plan
from .full_kl import compact_independent_qkv, export_adapter, full_kl, full_kl_ce, shared_frozen_teacher
from .model import load_checkpoint, load_lora_state_dict, mark_only_lora_trainable
from .train import Optim, dist_init, lr_at


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt',required=True,help='Original full-attention source checkpoint')
    ap.add_argument('--adapter',required=True,help='PTE adapter; source checkpoint must not contain merged adapter weights')
    ap.add_argument('--data',required=True,help='JSON list of {path,weight}; paths are PackedStream directories')
    ap.add_argument('--out',required=True)
    ap.add_argument('--resume')
    ap.add_argument('--seq-len',type=int,default=8192)
    ap.add_argument('--batch',type=int,default=1)
    ap.add_argument('--accum',type=int,default=8)
    ap.add_argument('--steps',type=int,required=True)
    ap.add_argument('--max-hours',type=float,default=156)
    ap.add_argument('--lr',type=float,default=5e-6)
    ap.add_argument('--min-lr',type=float,default=1e-6)
    ap.add_argument('--warmup',type=int,default=50)
    ap.add_argument('--weight-decay',type=float,default=.01)
    ap.add_argument('--clip',type=float,default=1.)
    ap.add_argument('--window',type=int,default=512)
    ap.add_argument('--chunk',type=int,default=1024)
    ap.add_argument('--temperature',type=float,default=1.)
    ap.add_argument('--compile',type=int,default=1)
    ap.add_argument('--grad-ckpt',type=int,default=0)
    ap.add_argument('--compact-legacy-qkv',type=int,default=1)
    ap.add_argument('--save-every',type=int,default=100)
    ap.add_argument('--log-every',type=int,default=10)
    ap.add_argument('--seed',type=int,default=20260929)
    ap.add_argument('--answer-mix',type=float,default=0.,help='Extra answer mean share in KL, preserving all-position supervision')
    ap.add_argument('--ce-weight',type=float,default=0.,help='Additional separately normalized answer CE')
    ap.add_argument('--single-pass',type=int,choices=[0,1],default=0,
                    help='Fixed global schedule without replacement; requires prepacked replay corpora, including text')
    a=ap.parse_args()
    if min(a.seq_len,a.batch,a.accum,a.steps,a.chunk,a.save_every,a.log_every)<1:
        ap.error('Lengths, batches, accumulation, steps, chunks and intervals must be positive')
    if not 0<=a.answer_mix<1:ap.error('answer-mix must be in [0,1)')
    if a.ce_weight<0 or (a.ce_weight and a.answer_mix):ap.error('CE requires nonnegative weight and answer-mix=0')
    rank,world,local=dist_init();device=torch.device(_accel.device(local))
    torch.set_num_threads(4);torch.manual_seed(a.seed)
    if torch.cuda.is_available():torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    saved=torch.load(a.resume,map_location='cpu',weights_only=False) if a.resume else None
    if saved and saved['world']!=world:
        raise ValueError('Resume requires the original world size for identical data ordering')
    if saved:
        for key in ['seq_len','batch','accum','steps','lr','min_lr','warmup','weight_decay','window','temperature','seed','answer_mix','ce_weight','single_pass']:
            if saved['args'].get(key,0.)!=vars(a)[key]:
                raise ValueError(f'Resume setting differs: {key}')
    model,cfg=load_checkpoint(a.ckpt,device,torch.bfloat16,attention='pte',window=a.window,
                              sink=0,hidden_only=True,grad_ckpt=bool(a.grad_ckpt))
    adapter=saved['adapter'] if saved else torch.load(a.adapter,map_location='cpu',weights_only=False)
    load_lora_state_dict(model,adapter.get('state_dict',adapter))
    mark_only_lora_trainable(model)
    if a.compact_legacy_qkv:compact_independent_qkv(model)
    teacher=shared_frozen_teacher(model)
    model.train()
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=Optim(params,a.lr,a.weight_decay,world)
    specs=json.loads(Path(a.data).read_text())
    manifest=Path(a.data).parent/'data_manifest.json'
    manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest() if manifest.exists() else None
    if not specs or any(s['weight']<=0 for s in specs):raise ValueError('Positive corpus weights required')
    if a.single_pass and any(s.get('kind')!='replay' for s in specs):
        raise ValueError('Single-pass training requires all corpora to be prepacked with boundary masks')
    streams=[(ReplayStream if s.get('kind')=='replay' else PackedStream)(
        s['path'],a.seq_len,a.batch,rank,world,a.seed+i,device) for i,s in enumerate(specs)]
    weights=[s['weight'] for s in specs]
    schedule=None
    if a.single_pass:
        schedules,docs,_=single_pass_plan([len(s.ids) for s in streams],weights,
            world=world,batch=a.batch,batches_per_rank=a.steps*a.accum,seed=a.seed)
        schedule=schedules[rank]
        for i,stream in enumerate(streams):
            stream.docs=docs[rank][i];stream.repeat=False
    rng=random.Random(a.seed+rank)
    start_step=0;saved_counts=None
    if saved:
        if saved['corpora']!=specs:raise ValueError('Resume corpus manifest differs')
        if saved.get('data_manifest_sha256',manifest_hash)!=manifest_hash:raise ValueError('Resume data manifest changed')
        optimizer.load_state_dict(saved['optimizer'])
        local_state=saved['streams'][rank]
        for stream,state in zip(streams,local_state['streams']):stream.load_state(state)
        rng.setstate(local_state['rng'])
        torch.set_rng_state(local_state['torch_rng'])
        _accel.set_rng_state(local_state.get('accel_rng',local_state['cuda_rng']),device)
        start_step=saved['step'];saved_counts=saved.get('token_counts');del saved
        if schedule is not None:
            for i,stream in enumerate(streams):
                if stream.ptr!=schedule[:start_step*a.accum].count(i)*a.batch:
                    raise ValueError('Resume single-pass cursor does not match completed optimizer steps')
    do_compile=a.compile and _accel.compile_available()
    if a.compile and not do_compile and rank==0:print('[warn] 当前 Python 不支持 torch.compile,改走 eager')
    sf=torch.compile(model) if do_compile else model
    tf=torch.compile(teacher) if do_compile else teacher
    tokens_per_step=a.seq_len*a.batch*a.accum*world
    if rank==0:
        (out/'config.json').write_text(json.dumps(dict(args=vars(a),corpora=specs,world=world,
            tokens_per_step=tokens_per_step,trainable=sum(p.numel() for p in params),
            objective=('temperature^2 * mean_valid KL + ce_weight * mean_verified_answer CE; separate means per microbatch'
                       if a.ce_weight else 'temperature^2 * ((1-answer_mix)*mean_valid KL + answer_mix*mean_answer KL)'),
            data_manifest_sha256=manifest_hash,
            vocab=cfg.vocab_size,torch=torch.__version__),indent=2))

    def save(step):
        global_counts=counts.clone()
        if world>1:dist.all_reduce(global_counts)
        local_state=dict(streams=[s.state() for s in streams],rng=rng.getstate(),
                         torch_rng=torch.get_rng_state(),accel_rng=_accel.rng_state(device))
        states=[None]*world if rank==0 else None
        if world>1:dist.gather_object(local_state,states,dst=0)
        else:states=[local_state]
        if rank==0:
            state=dict(adapter=export_adapter(model),optimizer=optimizer.state_dict(),streams=states,token_counts=global_counts.cpu(),
                       step=step,world=world,args=vars(a),corpora=specs,data_manifest_sha256=manifest_hash)
            tmp=out/'last.pt.tmp';torch.save(state,tmp);os.replace(tmp,out/'last.pt')
            torch.save(dict(state_dict=state['adapter'],step=step),out/f'step{step}.adapter.pt')
            del state
        if world>1:dist.barrier()

    begin=time.monotonic();interval_begin=begin;interval_tokens=0;last_saved=-1
    # Counts are additive across ranks and saved, so resumed token accounting is exact.
    counts=torch.zeros((len(specs),4),device=device,dtype=torch.float64)
    if saved_counts is not None:counts.copy_(saved_counts.to(device)/world)
    interval_by_corpus=torch.zeros((len(specs),3),device=device,dtype=torch.float64)
    for step in range(start_step,a.steps):
        loss_sum=torch.zeros((),device=device)
        components=torch.zeros(2,device=device)
        lr=lr_at(step,a.steps,a.warmup,a.lr,a.min_lr)
        for micro in range(a.accum):
            corpus_id=(schedule[step*a.accum+micro] if schedule is not None else
                       rng.choices(range(len(streams)),weights=weights,k=1)[0])
            stream=streams[corpus_id]
            ids,doc_ids,mask,n_types=stream.next()
            if doc_ids is not None:
                mask=mask.bool() & (doc_ids[:,:-1]==doc_ids[:,1:])
            valid=(mask>0).sum();answers=(mask==2).sum()
            counts[corpus_id,0]+=valid;counts[corpus_id,1]+=answers
            counts[corpus_id,2]+=mask.numel();counts[corpus_id,3]+=1
            row_weight=position_weights(mask,a.answer_mix) if a.answer_mix else (mask>0)
            x=ids[:,:-1]
            with torch.no_grad(),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                ht=tf(x)
            hs=sf(x,n_types=n_types)
            if a.ce_weight:
                loss,parts=full_kl_ce(hs,model.out_weight(),ht,teacher.out_weight(),ids[:,1:],
                    valid_mask=mask>0,answer_mask=mask==2,ce_scale=a.ce_weight,
                    chunk_size=a.chunk,temperature=a.temperature)
            else:
                loss=full_kl(hs,model.out_weight(),ht,teacher.out_weight(),mask=row_weight,
                             chunk_size=a.chunk,temperature=a.temperature)
                parts=torch.stack((loss.detach(),torch.zeros_like(loss)))
            (loss/a.accum).backward()
            loss_sum.add_(loss.detach()/a.accum)
            components.add_(parts/a.accum)
            interval_by_corpus[corpus_id,:2]+=parts;interval_by_corpus[corpus_id,2]+=1
        if world>1:
            dist.all_reduce(loss_sum);loss_sum/=world
            dist.all_reduce(components);components/=world
        if not torch.isfinite(loss_sum):raise FloatingPointError(f'Nonfinite loss at step {step+1}')
        gn=optimizer.step(lr,a.clip)
        if not math.isfinite(gn):raise FloatingPointError(f'Nonfinite gradient at step {step+1}')
        interval_tokens+=tokens_per_step
        if (step+1)%a.log_every==0 or step==start_step:
            _accel.synchronize();now=time.monotonic()
            global_counts=counts.clone();global_losses=interval_by_corpus.clone()
            if world>1:dist.all_reduce(global_counts);dist.all_reduce(global_losses)
            if rank==0:
                record=dict(step=step+1,tokens=(step+1)*tokens_per_step,loss=float(loss_sum),
                            kl=float(components[0]),ce=float(components[1]),ce_weight=a.ce_weight,lr=lr,
                            grad_norm=gn,tokens_per_s=interval_tokens/(now-interval_begin),
                            peak_gib=_accel.max_memory_allocated()/2**30,elapsed_s=now-begin,
                            valid_tokens=int(global_counts[:,0].sum()),answer_tokens=int(global_counts[:,1].sum()),
                            by_corpus={specs[i].get('name',str(i)):dict(valid_tokens=int(c[0]),answer_tokens=int(c[1]),
                                input_positions=int(c[2]),microbatches=int(c[3]),
                                kl=float(global_losses[i,0]/global_losses[i,2]) if global_losses[i,2]>0 else None,
                                ce=float(global_losses[i,1]/global_losses[i,2]) if global_losses[i,2]>0 else None)
                                for i,c in enumerate(global_counts)})
                line=json.dumps(record);print(line,flush=True)
                with (out/'train.jsonl').open('a') as f:f.write(line+'\n')
            interval_begin=now;interval_tokens=0
            interval_by_corpus.zero_()
        stop=torch.tensor(int(time.monotonic()-begin>=a.max_hours*3600),device=device)
        if world>1:dist.all_reduce(stop,op=dist.ReduceOp.MAX)
        if step==0 or (step+1)%a.save_every==0 or step+1==a.steps or stop.item():
            save(step+1);last_saved=step+1
        if stop.item():break
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
