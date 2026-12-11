"""All-position, full-vocabulary forward KL without sequence-sized logits.

Teacher tensors are detached. BF16 projection operands use tensor cores with
FP32 logits, normalization, and loss reduction. Chunk size only changes the
execution, never the vocabulary or positions included in the objective.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from dataclasses import replace
from torch.utils.checkpoint import checkpoint

from . import _accel


def _compiled(fn):
    """torch.compile(fullgraph=True),平台不支持时(如 Python 3.14)原样返回。"""
    return torch.compile(fn, fullgraph=True) if _accel.compile_available() else fn


class IndependentQKVLoRA(torch.nn.Module):
    """Preserve three independent legacy adapters without trainable zero blocks."""
    def __init__(self, fused, sizes):
        super().__init__()
        self.base = fused.base
        self.scaling = fused.scaling
        self.sizes = tuple(sizes)
        self.rank = fused.r // len(sizes)
        self.lora_A = fused.lora_A
        blocks=[]; offset=0
        for i, size in enumerate(sizes):
            b=fused.lora_B[offset:offset+size]
            if torch.count_nonzero(b[:, :i*self.rank]) or torch.count_nonzero(b[:, (i+1)*self.rank:]):
                raise ValueError("Adapter is not an independent block-diagonal Q/K/V adapter")
            blocks.append(b[:, i*self.rank:(i+1)*self.rank])
            offset+=size
        self.lora_B=torch.nn.Parameter(torch.cat(blocks,0).detach())

    def forward(self, x):
        parts=F.linear(x,self.lora_A).split(self.rank,dim=-1)
        b=self.lora_B.split(self.sizes,dim=0)
        delta=torch.cat([F.linear(part,weight) for part,weight in zip(parts,b)],dim=-1)
        return F.linear(x,self.base.weight)+delta*self.scaling

    def expanded_b(self):
        return torch.block_diag(*self.lora_B.split(self.sizes,dim=0))


def compact_independent_qkv(model):
    """Call only for a legacy adapter with independently trained Q/K/V factors."""
    from .model import LoRALinear
    cfg=model.cfg
    sizes=(cfg.n_heads*cfg.head_dim,cfg.n_kv_heads*cfg.head_dim,cfg.n_kv_heads*cfg.head_dim)
    for layer in model.layers:
        old=layer.qkv
        if not isinstance(old,LoRALinear) or old.r%3:
            raise ValueError("Expected a converted legacy Q/K/V adapter")
        layer.qkv=IndependentQKVLoRA(old,sizes)


def export_adapter(model):
    """Export in the standard fused adapter format, expanding only on CPU."""
    from .model import lora_state_dict
    state=lora_state_dict(model)
    for name, module in model.named_modules():
        if isinstance(module,IndependentQKVLoRA):
            b=state[name+'.lora_B']
            state[name+'.lora_B']=torch.block_diag(*b.split(module.sizes,dim=0))
    return state


def shared_frozen_teacher(student):
    """Share the unmodified frozen source weights, excluding every adapter."""
    from .model import PTEModel
    cfg=replace(student.cfg,attention='full',grad_ckpt=False,hidden_only=True)
    with torch.device('meta'):
        teacher=PTEModel(cfg,init=False)
    state={k.replace('.base.','.'):v for k,v in student.state_dict().items()
           if '.lora_A' not in k and '.lora_B' not in k}
    teacher.load_state_dict(state,strict=True,assign=True)
    teacher.eval().requires_grad_(False)
    return teacher


def project_fp32(hidden, weight):
    if hidden.dtype in (torch.bfloat16, torch.float16):
        if hidden.device.type == "cuda":
            return torch.mm(hidden, weight.t(), out_dtype=torch.float32)
        # XPU 的 aten::mm 暂不支持 out_dtype(torch 2.9):转 fp32 乘,数值只高不低
        return torch.mm(hidden.float(), weight.float().t())
    return F.linear(hidden.float(), weight.float())


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return project_fp32(hidden, weight)

    @staticmethod
    def backward(ctx, grad):
        h, w = ctx.saved_tensors
        g = grad.to(h.dtype)
        return g @ w, (g.t() @ h if w.requires_grad else None)


@_compiled
def _loss_and_gradient(student, teacher, row_weight, temperature: float):
    ls = F.log_softmax(student / temperature, dim=-1)
    lt = F.log_softmax(teacher / temperature, dim=-1)
    pt = lt.exp()
    loss = ((pt * (lt - ls)).sum(-1) * row_weight).sum() * temperature**2
    grad = (ls.exp() - pt) * (row_weight[:, None] * temperature)
    return loss, grad


class _FullKL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, student_weight, teacher, teacher_weight,
                row_weight, chunk_size, temperature):
        dh = torch.empty_like(student)
        dw = (torch.zeros_like(student_weight, dtype=torch.float32)
              if student_weight.requires_grad else None)
        loss = torch.zeros((), device=student.device, dtype=torch.float32)
        for start in range(0, student.shape[0], chunk_size):
            stop = min(start + chunk_size, student.shape[0])
            hs = student[start:stop]
            zs = project_fp32(hs, student_weight)
            zt = project_fp32(teacher[start:stop], teacher_weight)
            part, dz = _loss_and_gradient(zs, zt, row_weight[start:stop], temperature)
            dz = dz.to(student.dtype)
            dh[start:stop] = dz @ student_weight
            if dw is not None:
                dw.add_(project_fp32(dz.t(), hs.t()))
            loss.add_(part)
        ctx.save_for_backward(dh, dw)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        dh, dw = ctx.saved_tensors
        return dh * grad_output, (dw * grad_output if dw is not None else None), None, None, None, None, None


def full_kl(student, student_weight, teacher, teacher_weight, *, mask=None,
            chunk_size=512, temperature=1.0):
    """Mean KL(teacher || student), multiplied by temperature squared.

Supports a nonnegative per-position mask/weight. Normalization is over the
sum of weights. Inputs are final hidden states, not logits. First-order only.
"""
    if chunk_size < 1 or temperature <= 0:
        raise ValueError("chunk_size and temperature must be positive")
    hs = student.reshape(-1, student.shape[-1])
    ht = teacher.detach().reshape(-1, teacher.shape[-1])
    if hs.shape[0] != ht.shape[0] or student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError("Teacher and student must share positions and vocabulary")
    w = (torch.ones(hs.shape[0], device=hs.device, dtype=torch.float32)
         if mask is None else mask.reshape(-1).to(device=hs.device, dtype=torch.float32))
    w = w / w.sum().clamp_min(1)
    return _FullKL.apply(hs, student_weight, ht, teacher_weight.detach(), w, chunk_size, temperature)


def reference_kl(student, student_weight, teacher, teacher_weight, *, chunk_size=512):
    """Checkpointed PyTorch reference; same full vocabulary and FP32 logits."""
    hs = student.reshape(-1, student.shape[-1])
    ht = teacher.detach().reshape(-1, teacher.shape[-1])
    def block(x, y):
        ls = F.log_softmax(_Projection.apply(x, student_weight), -1)
        lt = F.log_softmax(project_fp32(y, teacher_weight.detach()), -1)
        return F.kl_div(ls, lt, log_target=True, reduction="sum") / hs.shape[0]
    total = torch.zeros((), device=hs.device)
    for start in range(0, len(hs), chunk_size):
        total = total + checkpoint(block, hs[start:start+chunk_size], ht[start:start+chunk_size], use_reentrant=False)
    return total


@_compiled
def _joint_loss_and_gradient(student, teacher, kl_weight, answer_weight,
                             targets, ce_scale: float, temperature: float):
    ls = F.log_softmax(student / temperature, dim=-1)
    lt = F.log_softmax(teacher / temperature, dim=-1)
    ps, pt = ls.exp(), lt.exp()
    kl = ((pt * (lt - ls)).sum(-1) * kl_weight).sum() * temperature**2
    # CE uses the untempered distribution. At T=1 both objectives share softmax.
    lc = ls if temperature == 1.0 else F.log_softmax(student, dim=-1)
    pc = ps if temperature == 1.0 else lc.exp()
    ce = -(lc.gather(1, targets[:, None]).squeeze(1) * answer_weight).sum()
    grad = (ps - pt) * (kl_weight[:, None] * temperature)
    cw = answer_weight[:, None] * ce_scale
    grad = grad + pc * cw
    grad.scatter_add_(1, targets[:, None], -cw)
    return kl, ce, grad


class _FullKLCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student, student_weight, teacher, teacher_weight,
                kl_weight, answer_weight, targets, ce_scale, chunk_size, temperature):
        dh = torch.empty_like(student)
        dw = (torch.zeros_like(student_weight, dtype=torch.float32)
              if student_weight.requires_grad else None)
        parts = torch.zeros(2, device=student.device, dtype=torch.float32)
        for start in range(0, student.shape[0], chunk_size):
            stop = min(start + chunk_size, student.shape[0])
            hs = student[start:stop]
            zs = project_fp32(hs, student_weight)
            zt = project_fp32(teacher[start:stop], teacher_weight)
            kl, ce, dz = _joint_loss_and_gradient(
                zs, zt, kl_weight[start:stop], answer_weight[start:stop],
                targets[start:stop], ce_scale, temperature)
            dz = dz.to(student.dtype)
            dh[start:stop] = dz @ student_weight
            if dw is not None:
                dw.add_(project_fp32(dz.t(), hs.t()))
            parts[0].add_(kl); parts[1].add_(ce)
        ctx.save_for_backward(dh, dw)
        ctx.mark_non_differentiable(parts)
        return parts[0] + ce_scale * parts[1], parts

    @staticmethod
    def backward(ctx, grad_output, grad_parts):
        dh, dw = ctx.saved_tensors
        return (dh * grad_output, dw * grad_output if dw is not None else None,
                None, None, None, None, None, None, None, None)


def full_kl_ce(student, student_weight, teacher, teacher_weight, targets, *,
               valid_mask, answer_mask, ce_scale=0.5, chunk_size=1024, temperature=1.0):
    """All-valid-position KL plus separately normalized answer CE.

    Targets and masks refer to next-token prediction positions. Answer positions
    retain KL. Empty answer masks give CE=0. Returns loss and detached [KL, CE].
    Both terms reuse the same vocabulary projections; only one hidden gradient
    is stored, independent of sequence length times vocabulary size.
    """
    if chunk_size < 1 or temperature <= 0 or ce_scale < 0:
        raise ValueError('Invalid chunk size, temperature, or CE scale')
    hs = student.reshape(-1, student.shape[-1])
    ht = teacher.detach().reshape(-1, teacher.shape[-1])
    if hs.shape[0] != ht.shape[0] or student_weight.shape[0] != teacher_weight.shape[0]:
        raise ValueError('Teacher and student must share positions and vocabulary')
    valid = valid_mask.reshape(-1).to(device=hs.device, dtype=torch.bool)
    answer = answer_mask.reshape(-1).to(device=hs.device, dtype=torch.bool) & valid
    target = targets.reshape(-1).to(device=hs.device, dtype=torch.long)
    if valid.numel() != len(hs) or answer.numel() != len(hs) or target.numel() != len(hs):
        raise ValueError('Target and mask shapes must match hidden positions')
    target = torch.where(answer, target, 0)  # permits ignored/padded targets=-100
    kw = valid.float() / valid.sum().clamp_min(1)
    aw = answer.float() / answer.sum().clamp_min(1)
    return _FullKLCE.apply(hs, student_weight, ht, teacher_weight.detach(), kw, aw,
                           target, ce_scale, chunk_size, temperature)
