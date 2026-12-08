import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from pte.data.replay import ReplayStream,position_weights


class ReplayTests(unittest.TestCase):
    def test_answer_mean_keeps_context_and_excludes_padding(self):
        labels=torch.tensor([[1,1,1,2,0]])
        w=position_weights(labels,.5)
        torch.testing.assert_close(w,torch.tensor([[.125,.125,.125,.625,0.]]))
        torch.testing.assert_close(w.sum(),torch.tensor(1.))
        x=torch.randn(1,5,7,requires_grad=True)
        teacher=torch.randn_like(x).softmax(-1)
        row=(teacher*(teacher.log()-x.log_softmax(-1))).sum(-1)
        got=(row*w).sum()
        ref=.5*row[labels>0].mean()+.5*row[labels==2].mean()
        torch.testing.assert_close(got,ref)
        torch.testing.assert_close(torch.autograd.grad(got,x,retain_graph=True)[0],torch.autograd.grad(ref,x)[0])

    def test_no_answer_uses_all_valid_positions(self):
        labels=torch.tensor([[1,1,0,1]])
        torch.testing.assert_close(position_weights(labels,.5),torch.tensor([[1/3,1/3,0.,1/3]]))

    def test_distributed_partition_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'meta.json').write_text(json.dumps({'seq_len':4}))
            np.save(p/'ids.npy',np.arange(40,dtype=np.int32).reshape(8,5))
            np.save(p/'labels.npy',np.tile([1,1,2,0],(8,1)).astype(np.uint8))
            a=ReplayStream(d,4,1,0,2,31,'cpu');b=ReplayStream(d,4,1,1,2,31,'cpu')
            self.assertFalse(set(a.docs)&set(b.docs))
            a.next();state=a.state();wanted=[a.next()[0] for _ in range(7)]
            c=ReplayStream(d,4,1,0,2,31,'cpu');c.load_state(state)
            for want in wanted:torch.testing.assert_close(c.next()[0],want)


if __name__=='__main__':unittest.main()
