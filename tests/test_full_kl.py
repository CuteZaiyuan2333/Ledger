import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from pte import _accel
import torch.nn.functional as F

from pte.full_kl import IndependentQKVLoRA, full_kl, shared_frozen_teacher, export_adapter, compact_independent_qkv
from pte.model import LoRALinear, PTEConfig, PTEModel, load_lora_state_dict, mark_only_lora_trainable


class AdapterTests(unittest.TestCase):
    def test_independent_qkv_forward_and_gradients(self):
        torch.manual_seed(4)
        base=torch.nn.Linear(16,32,bias=False).requires_grad_(False)
        fused=LoRALinear(base,12,24)
        sizes=(16,8,8)
        with torch.no_grad():
            fused.lora_B.copy_(torch.block_diag(*[torch.randn(s,4)*.03 for s in sizes]))
        compact=IndependentQKVLoRA(fused,sizes)
        x=torch.randn(17,16)
        a=fused(x);b=compact(x)
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-6)
        ga,gb=torch.autograd.grad(a.square().sum(),[fused.lora_A,fused.lora_B])
        ca,cb=torch.autograd.grad(b.square().sum(),[compact.lora_A,compact.lora_B])
        torch.testing.assert_close(ga,ca,rtol=2e-5,atol=2e-6)
        offset=0;blocks=[]
        for i,s in enumerate(sizes):
            blocks.append(gb[offset:offset+s,i*4:(i+1)*4]);offset+=s
        torch.testing.assert_close(torch.cat(blocks),cb,rtol=2e-5,atol=2e-6)

    def test_teacher_excludes_adapters_and_export_roundtrip(self):
        cfg=PTEConfig(vocab_size=128,d_model=16,n_layers=2,n_heads=2,n_kv_heads=1,head_dim=8,d_ff=32)
        m=PTEModel(cfg)
        for layer in m.layers:
            layer.qkv=LoRALinear(layer.qkv,12,24)
            sizes=(16,8,8)
            with torch.no_grad():layer.qkv.lora_B.copy_(torch.block_diag(*[torch.randn(s,4)*.03 for s in sizes]))
        mark_only_lora_trainable(m)
        compact_independent_qkv(m)
        t=shared_frozen_teacher(m)
        self.assertFalse(any(p.requires_grad for p in t.parameters()))
        self.assertEqual(t.layers[0].qkv.weight.data_ptr(),m.layers[0].qkv.base.weight.data_ptr())
        self.assertEqual(t.cfg.attention,'full');self.assertEqual(m.cfg.attention,'pte')
        state=export_adapter(m)
        fresh=PTEModel(cfg)
        fresh.load_state_dict(t.state_dict(),strict=True)
        load_lora_state_dict(fresh,state)
        x=torch.randn(7,16)
        torch.testing.assert_close(m.layers[0].qkv(x),fresh.layers[0].qkv(x),rtol=1e-6,atol=1e-6)


@unittest.skipUnless(_accel.backend() != 'cpu','accelerator required')
class KLTests(unittest.TestCase):
    def test_full_vocabulary_mask_and_near_matching_distributions(self):
        torch.manual_seed(4)
        h=torch.randn(33,64,device=_accel.DEV,dtype=torch.bfloat16,requires_grad=True)
        w=(torch.randn(151936,64,device=_accel.DEV,dtype=torch.bfloat16)*.03).requires_grad_(True)
        t=(h.detach().float()+.01*torch.randn_like(h.float())).bfloat16()
        mask=(torch.arange(33,device=_accel.DEV)%3!=0).float()
        ls=F.log_softmax(F.linear(h.float(),w.float()),-1)
        lt=F.log_softmax(F.linear(t.float(),w.detach().float()),-1)
        ref=(F.kl_div(ls,lt,reduction='none',log_target=True).sum(-1)*mask).sum()/mask.sum()
        rg=torch.autograd.grad(ref,[h,w])
        loss=full_kl(h,w,t,w,mask=mask,chunk_size=16)
        gg=torch.autograd.grad(loss,[h,w])
        torch.testing.assert_close(loss,ref,atol=2e-6,rtol=.01)
        for a,b in zip(rg,gg):
            self.assertLess(float((a.float()-b.float()).norm()/a.float().norm()),.02)
        self.assertEqual(int(torch.count_nonzero(gg[0][mask==0])),0)


if __name__=='__main__':unittest.main()
