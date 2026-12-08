"""Memory-efficient chunked linear cross-entropy loss for long-context LM training."""
import torch
import torch.nn.functional as F


class FastTritonChunkedCEFn(torch.autograd.Function):
    """Chunked linear + cross-entropy avoiding full [M, V] logit materialization."""

    @staticmethod
    def forward(ctx, h, weight, targets, chunk_size=2048, use_fp8=False):
        M, D = h.shape
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        h_c = h.contiguous()
        w_c = weight.contiguous()
        dh = torch.empty_like(h_c) if need_grad else None
        dw = torch.zeros(w_c.shape, device=w_c.device, dtype=torch.float32) if ctx.needs_input_grad[1] else None
        total_loss = torch.zeros((), device=h_c.device, dtype=torch.float32)
        inv_m = 1.0 / float(M)

        for i in range(0, M, chunk_size):
            end = min(i + chunk_size, M)
            hc = h_c[i:end]
            tc = targets[i:end]
            logits = F.linear(hc, w_c).float()
            loss_sum = F.cross_entropy(logits, tc, reduction="sum")
            total_loss += loss_sum
            if need_grad:
                probs = torch.softmax(logits, dim=-1)
                probs[torch.arange(end - i, device=logits.device), tc] -= 1.0
                dlogits = (probs * inv_m).to(w_c.dtype)
                if ctx.needs_input_grad[0]:
                    dh[i:end] = dlogits @ w_c
                if ctx.needs_input_grad[1]:
                    dw.add_(dlogits.t() @ hc)

        ctx.save_for_backward(dh, dw.to(weight.dtype) if dw is not None else None)
        return total_loss * inv_m

    @staticmethod
    def backward(ctx, grad_output):
        dh, dw = ctx.saved_tensors
        g = grad_output.to(dh.dtype) if dh is not None else grad_output
        return (dh * g if dh is not None else None), (dw * grad_output.to(dw.dtype) if dw is not None else None), None, None, None
