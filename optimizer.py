import math

import mlx.core as mx
import mlx.optimizers as optim


def lr_schedule(learning_rate, min_lr, warmup_iters, lr_decay_iters):
    """
    nanoGPT's schedule: linear warmup to learning_rate over warmup_iters, cosine decay to min_lr
    at lr_decay_iters, then min_lr. Returns a function of the (array) step that MLX optimizers
    accept as a learning rate.
    """
    def schedule(step):
        step = step.astype(mx.float32)
        warmup = learning_rate * (step + 1) / (warmup_iters + 1)
        decay_ratio = mx.clip((step - warmup_iters) / max(lr_decay_iters - warmup_iters, 1), 0.0, 1.0)
        cosine = min_lr + 0.5 * (1.0 + mx.cos(math.pi * decay_ratio)) * (learning_rate - min_lr)
        return mx.where(step < warmup_iters, warmup, cosine)
    return schedule


def configure_optimizer(learning_rate, weight_decay, betas, eps=1e-8):
    """
    AdamW (with PyTorch-style bias correction) where weight decay applies only to parameters
    with 2 or more dimensions: matmul weights and embeddings decay; biases and LayerNorm scales don't.
    learning_rate can be a float or a schedule from lr_schedule.
    """
    decay = optim.AdamW(learning_rate=learning_rate, betas=betas, eps=eps,
                        weight_decay=weight_decay, bias_correction=True)
    no_decay = optim.AdamW(learning_rate=learning_rate, betas=betas, eps=eps,
                           weight_decay=0.0, bias_correction=True)
    return optim.MultiOptimizer([decay, no_decay], [lambda path, w: w.ndim >= 2])
