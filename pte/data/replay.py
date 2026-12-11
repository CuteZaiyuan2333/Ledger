"""Fixed-length packs of complete teacher conversations with answer boundaries."""
from __future__ import annotations
import json
import random
from pathlib import Path
import numpy as np
import torch


def position_weights(labels, answer_mix):
    """(1-a) mean over valid positions + a mean over answer positions.

    Labels: 0 padding/boundary, 1 context, 2 answer. Without answers this
    reduces to the ordinary valid-position mean. Answers label the *input*
    position whose next-token distribution predicts an answer token.
    """
    if not 0 <= answer_mix < 1:
        raise ValueError('answer_mix must be in [0, 1)')
    valid=(labels>0).float();answer=(labels==2).float()
    base=valid/valid.sum().clamp_min(1)
    am=answer/answer.sum().clamp_min(1)
    return torch.where(answer.sum()>0,(1-answer_mix)*base+answer_mix*am,base)


class ReplayStream:
    def __init__(self,data_dir,seq_len,n_slots,rank=0,world=1,seed=0,device=None,repeat=True):
        p=Path(data_dir);self.meta=json.loads((p/'meta.json').read_text())
        assert self.meta['seq_len']==seq_len
        if device is None:
            from .. import _accel
            device=_accel.DEV
        self.L,self.B,self.dev=seq_len,n_slots,device
        self.repeat=repeat
        self.ids=np.load(p/'ids.npy',mmap_mode='r')
        self.labels=np.load(p/'labels.npy',mmap_mode='r')
        assert self.ids.shape==(len(self.labels),seq_len+1)
        assert self.labels.shape[1]==seq_len
        self.docs=list(range(rank,len(self.ids),world))
        assert len(self.docs)>=n_slots
        self.rng=random.Random(seed+rank*97);self.rng.shuffle(self.docs)
        self.ptr=0;self.epoch=0;self.n_seen=0

    def next(self):
        if not self.repeat and self.ptr+self.B>len(self.docs):
            raise RuntimeError('Single-pass corpus exhausted; sample reuse is forbidden')
        chosen=[]
        for _ in range(self.B):
            if self.ptr>=len(self.docs):
                self.ptr=0;self.epoch+=1;self.rng.shuffle(self.docs)
            chosen.append(self.docs[self.ptr]);self.ptr+=1
        ids=np.asarray(self.ids[chosen],dtype=np.int64)
        labels=np.asarray(self.labels[chosen],dtype=np.uint8)
        n_types=max(len(np.unique(x[:-1])) for x in ids)
        self.n_seen+=int((labels>0).sum())
        return torch.from_numpy(ids).to(self.dev),None,torch.from_numpy(labels).to(self.dev),n_types

    def state(self):
        return dict(docs=list(self.docs),ptr=self.ptr,epoch=self.epoch,n_seen=self.n_seen,rng=self.rng.getstate(),repeat=self.repeat)

    def load_state(self,s):
        if s.get('repeat',True)!=self.repeat:
            raise ValueError('Resume sample-reuse policy differs')
        if not self.repeat and (s['docs']!=self.docs or s['epoch']!=0 or not 0<=s['ptr']<=len(self.docs)):
            raise ValueError('Resume single-pass row plan or cursor differs')
        self.docs=list(s['docs']);self.ptr=s['ptr'];self.epoch=s['epoch'];self.n_seen=s['n_seen'];self.rng.setstate(s['rng'])
