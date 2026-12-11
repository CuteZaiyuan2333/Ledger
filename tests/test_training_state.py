import argparse
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import importlib.util
import unittest

import numpy as np
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch

from pte import _accel
import torch.distributed as dist

from pte.train import build_model


def _replica_worker(rank, rendezvous):
    os.environ['GLOO_SOCKET_IFNAME']='lo'
    torch.set_num_threads(2);torch.manual_seed(17+rank)
    dist.init_process_group('gloo',init_method='file://'+rendezvous,rank=rank,world_size=2)
    a=argparse.Namespace(ckpt=None,adapter=None,lora_r=4,lora_targets='qkv,o',grad_ckpt=0,
        arch='vocab_size=128,d_model=16,n_layers=2,n_heads=2,n_kv_heads=1,head_dim=8,d_ff=32')
    model,_,_=build_model(a,'cpu')
    flat=torch.cat([p.detach().flatten() for p in model.parameters()])
    gathered=[torch.empty_like(flat) for _ in range(2)]
    dist.all_gather(gathered,flat)
    assert torch.equal(*gathered),'Replicas with different initial RNG seeds were not synchronized'
    dist.destroy_process_group()


class TrainingStateTests(unittest.TestCase):
    def test_two_rank_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx=multiprocessing.get_context('spawn')
            ps=[ctx.Process(target=_replica_worker,args=(r,str(Path(tmp)/'rendezvous'))) for r in range(2)]
            for p in ps:p.start()
            for p in ps:
                p.join(60)
                if p.is_alive():p.terminate();p.join();self.fail('Distributed initialization timed out')
                self.assertEqual(p.exitcode,0)

    @unittest.skipUnless(_accel.backend() != 'cpu','accelerator required')
    @unittest.skipUnless(importlib.util.find_spec('liger_kernel'),'liger_kernel 未安装')
    def test_pretrain_liger_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);data=root/'data';data.mkdir()
            np.random.default_rng(3).integers(0,128,size=2048*12,dtype=np.int32).tofile(data/'tokens.bin')
            (np.arange(13,dtype=np.int64)*2048).tofile(data/'doc_offsets.bin')
            (data/'meta.json').write_text(json.dumps(dict(total_tokens=2048*12,n_docs=12,vocab_size=256)))
            args=[sys.executable,'-m','pte.train','pretrain','--data',str(data),'--seq_len','1024',
                  '--batch','1','--accum','2','--steps','3','--warmup','0','--lr','0.0001',
                  '--min_lr','0.00001','--save_every','1','--log_every','1','--ce_backend','liger',
                  '--arch','vocab_size=256,d_model=64,n_layers=2,n_heads=1,n_kv_heads=1,head_dim=128,d_ff=128,window=64']
            subprocess.run(args+['--out',str(root/'continuous')],check=True,stdout=subprocess.DEVNULL)
            subprocess.run(args+['--out',str(root/'resumed'),'--resume',str(root/'continuous/step1.pt')],
                           check=True,stdout=subprocess.DEVNULL)
            a=torch.load(root/'continuous/final.pt',map_location='cpu',weights_only=False)
            b=torch.load(root/'resumed/final.pt',map_location='cpu',weights_only=False)
            self.assertEqual(a['step'],b['step'])
            for k in a['state_dict']:torch.testing.assert_close(a['state_dict'][k],b['state_dict'][k],rtol=0,atol=0)
            for x,y in zip(a['optimizer']['master'],b['optimizer']['master']):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            self.assertEqual(a['rank_states'][0]['stream'],b['rank_states'][0]['stream'])


if __name__=='__main__':unittest.main()
