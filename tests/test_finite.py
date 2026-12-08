import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pte.data.finite import single_pass_plan
from pte.data.replay import ReplayStream


class FiniteTests(unittest.TestCase):
    def test_global_quotas_and_no_reuse_across_ranks(self):
        schedules, docs, quotas = single_pass_plan([1000]*4, [.35,.20,.25,.20],
            world=2, batch=2, batches_per_rank=100, seed=91)
        self.assertEqual(quotas, [70,40,50,40])
        used=[]
        for rank in range(2):
            self.assertEqual(len(schedules[rank]),100)
            for corpus in range(4):
                self.assertEqual(len(docs[rank][corpus]),2*schedules[rank].count(corpus))
                used.extend((corpus,row) for row in docs[rank][corpus])
        self.assertEqual(len(used),400)
        self.assertEqual(len(set(used)),400)

    def test_short_corpus_cannot_be_replaced_or_oversampled(self):
        with self.assertRaisesRegex(ValueError,'reuse forbidden'):
            single_pass_plan([3,1000],[.5,.5],world=2,batch=1,batches_per_rank=10,seed=3)

    def test_two_rank_actual_streams_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[]
            for corpus in range(2):
                p=Path(d)/str(corpus);p.mkdir();paths.append(p)
                (p/'meta.json').write_text(json.dumps({'seq_len':4}))
                np.save(p/'ids.npy',np.arange(100,dtype=np.int32).reshape(20,5)+corpus*1000)
                np.save(p/'labels.npy',np.tile([1,1,2,0],(20,1)).astype(np.uint8))
            schedules,docs,_=single_pass_plan([20,20],[.5,.5],world=2,batch=2,batches_per_rank=8,seed=31)
            def make(rank):
                streams=[ReplayStream(p,4,2,rank,2,31,'cpu',repeat=False) for p in paths]
                for i,s in enumerate(streams):s.docs=docs[rank][i]
                return streams
            seen=[]
            for rank in range(2):
                streams=make(rank)
                for c in schedules[rank][:3]:seen.extend(streams[c].next()[0][:,0].tolist())
                state=[s.state() for s in streams]
                restored=make(rank)
                for s,st in zip(restored,state):s.load_state(st)
                for c in schedules[rank][3:]:
                    want=streams[c].next();got=restored[c].next()
                    torch.testing.assert_close(want[0],got[0]);torch.testing.assert_close(want[2],got[2])
                    seen.extend(got[0][:,0].tolist())
                for s in restored:
                    before=s.state()
                    with self.assertRaisesRegex(RuntimeError,'reuse is forbidden'):s.next()
                    self.assertEqual(s.state(),before)
                    self.assertEqual(s.epoch,0)
            self.assertEqual(len(seen),32)
            self.assertEqual(len(set(seen)),32)


if __name__=='__main__':unittest.main()
