import math

import torch


def warmup_cosine_scheduler(optimizer, warmup_epochs, total_epochs, steps_per_epoch):
    """Linear warmup, then cosine decay to 0. Call scheduler.step() once per optimizer step."""
    warmup_steps = warmup_epochs * steps_per_epoch
    decay_steps = max(1, (total_epochs - warmup_epochs) * steps_per_epoch)

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / decay_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
