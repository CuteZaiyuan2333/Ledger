import os, sys, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from pte import _accel
import torch.nn.functional as F

from pte.full_kl import full_kl, full_kl_ce


@unittest.skipUnless(_accel.backend() != 'cpu', 'accelerator required')
class JointLossTests(unittest.TestCase):
    def check_reference(self, temperature, answers, valid, train_head=False):
        torch.manual_seed(19)
        h = torch.randn(19, 64, device=_accel.DEV, dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(151936, 64, device=_accel.DEV, dtype=torch.bfloat16) * .04).requires_grad_(train_head)
        t = (h.detach().float() + .25 * torch.randn_like(h.float())).bfloat16()
        y = torch.randint(0, len(w), (19,), device=_accel.DEV)
        v = torch.tensor(valid, device=_accel.DEV, dtype=torch.bool)
        a = torch.tensor(answers, device=_accel.DEV, dtype=torch.bool) & v
        zs, zt = F.linear(h.float(), w.float()), F.linear(t.float(), w.detach().float())
        ls, lt = F.log_softmax(zs / temperature, -1), F.log_softmax(zt / temperature, -1)
        kl = (F.kl_div(ls, lt, log_target=True, reduction='none').sum(-1) * v).sum() / v.sum().clamp_min(1) * temperature**2
        ce = (F.cross_entropy(zs, y, reduction='none') * a).sum() / a.sum().clamp_min(1)
        ref = kl + .5 * ce
        inputs = [h, w] if train_head else [h]
        rg = torch.autograd.grad(ref, inputs)
        ignored_y = torch.where(a, y, -100)
        got, parts = full_kl_ce(h, w, t, w, ignored_y, valid_mask=v, answer_mask=a,
                                ce_scale=.5, temperature=temperature, chunk_size=8)
        gg = torch.autograd.grad(got, inputs)
        torch.testing.assert_close(got, ref, rtol=.002, atol=2e-5)
        torch.testing.assert_close(parts, torch.stack((kl.detach(), ce.detach())), rtol=.005, atol=2e-5)
        self.assertFalse(parts.requires_grad)
        for g, want in zip(gg, rg):
            error = (g.float() - want.float()).norm() / want.float().norm().clamp_min(1e-20)
            self.assertLess(float(error), .02)
        self.assertEqual(int(torch.count_nonzero(gg[0][~v])), 0)
        if v.any():
            self.assertGreater(int(torch.count_nonzero(gg[0][v & ~a])), 0)

    def test_mixed_positions_full_vocab(self):
        self.check_reference(1., [False]*10 + [True]*6 + [False]*3, [True]*16 + [False]*3, True)

    def test_temperature_two(self):
        self.check_reference(2., [False]*10 + [True]*6 + [False]*3, [True]*16 + [False]*3)

    def test_plain_text(self):
        self.check_reference(1., [False]*19, [True]*16 + [False]*3)

    def test_all_padding(self):
        self.check_reference(1., [True]*19, [False]*19)

    def test_ce_gradient_changes_answers_only(self):
        torch.manual_seed(4)
        h = torch.randn(13, 64, device=_accel.DEV, dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(1024, 64, device=_accel.DEV, dtype=torch.bfloat16) * .03
        t = torch.randn_like(h)
        v = torch.arange(13, device=_accel.DEV) < 11
        a = (torch.arange(13, device=_accel.DEV) >= 7) & v
        y = torch.zeros(13, device=_accel.DEV, dtype=torch.long)
        base = full_kl(h, w, t, w, mask=v, chunk_size=8)
        gb = torch.autograd.grad(base, h)[0]
        joint, _ = full_kl_ce(h, w, t, w, y, valid_mask=v, answer_mask=a, chunk_size=8)
        gj = torch.autograd.grad(joint, h)[0]
        torch.testing.assert_close(gj[~a], gb[~a], rtol=0, atol=0)
        self.assertGreater(float((gj[a]-gb[a]).float().norm()), 0.)


if __name__ == '__main__':
    unittest.main()
