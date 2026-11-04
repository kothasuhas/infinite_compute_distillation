"""Time-averaged auxiliary gradient (research_plan.md v13): an EMA in parameter space, window k, decay 1 - 1/k, with
the bias correction 1 / (1 - decay^t). Only the auxiliary is averaged. k = 1 is the current gradient."""
import torch


def global_norm(tensors):
    return torch.sqrt(sum(t.detach().float().square().sum() for t in tensors))


class AuxEma:
    def __init__(self, k):
        self.k, self.decay = int(k), 1.0 - 1.0 / int(k)
        self.t = 0
        self.names = None  # the parameters the buffers belong to, when scoped
        self.buffers = None

    @torch.no_grad()
    def update(self, grads):
        """grads: one tensor per parameter (None: treated as zero)."""
        if self.buffers is None:
            self.buffers = [torch.zeros_like(p) if g is None else (1.0 - self.decay) * g.detach() for p, g in grads]
        else:
            self.buffers = [self.decay * b + (0.0 if g is None else (1.0 - self.decay) * g.detach())
                            for b, (_, g) in zip(self.buffers, grads)]
        self.t += 1

    def save(self, model, path, **extra):
        """The bias-corrected average, per parameter name, for the offline signal read (ema_signal.py)."""
        names = self.names or [n for n, p in model.named_parameters() if p.requires_grad]
        averaged = {n: a.detach().float().cpu() for n, a in zip(names, self.averaged())}
        torch.save({"ema": averaged, "t": self.t, "k": self.k, **extra}, path)

    def averaged(self):
        correction = 1.0 - self.decay ** self.t
        return [b / correction for b in self.buffers]
