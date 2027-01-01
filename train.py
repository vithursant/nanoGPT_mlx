"""
Train a GPT model on a single Apple silicon Mac with MLX.

$ python train.py configs/train_gpt2_shakespeare.py
$ python train.py configs/train_gpt2_owt.py --batch_size=4 --gradient_accumulation_steps=128
"""

import json
import math
import os
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten

from model import GPT, GPTConfig
from optimizer import configure_optimizer, lr_schedule

# -----------------------------------------------------------------------------
# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'gpt2_openwebtext_pretrain'
eval_interval = 250
log_interval = 10
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = False # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
tensorboard_log = True # log to tensorboard (needs tensorboardX)
# data
dataset = 'openwebtext'
gradient_accumulation_steps = 512 # used to simulate larger batch sizes
batch_size = 1 # micro-batch size
context_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
d_type = 'float32' # parameter dtype: 'float32' or 'bfloat16'
# adamw optimizer
learning_rate = 6e-4 # max learning rate
num_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= num_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# system
seed = 1337
compile = True # use mx.compile for the training step
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

tokens_per_iter = gradient_accumulation_steps * batch_size * context_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

os.makedirs(out_dir, exist_ok=True)
mx.random.seed(seed)
np.random.seed(seed)

# checkpoint paths
ckpt_path = os.path.join(out_dir, 'ckpt.safetensors')
ckpt_config_path = os.path.join(out_dir, 'config.json')
optimizer_path = os.path.join(out_dir, 'optimizer.safetensors')
train_state_path = os.path.join(out_dir, 'train_state.json')

# poor man's data loader
data_dir = os.path.join('data', dataset)

def get_batch(split):
    # recreate np.memmap every batch to avoid a memory leak, as per
    # https://stackoverflow.com/questions/45132940/numpy-memmap-memory-usage-want-to-iterate-once/61472122#61472122
    data = np.memmap(os.path.join(data_dir, f'{split}.bin'), dtype=np.uint16, mode='r')
    ix = np.random.randint(len(data) - context_size, size=(batch_size,))
    x = np.stack([data[i:i+context_size] for i in ix]).astype(np.int32)
    y = np.stack([data[i+1:i+1+context_size] for i in ix]).astype(np.int32)
    return mx.array(x), mx.array(y)

# attempt to derive vocab_size from the dataset
meta_path = os.path.join(data_dir, 'meta.json')
meta_vocab_size = None
if os.path.exists(meta_path):
    with open(meta_path) as f:
        meta_vocab_size = json.load(f)['vocab_size']
    print(f"found vocab_size = {meta_vocab_size} (inside {meta_path})")

# model init
iter_num = 0
best_val_loss = 1e9
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=context_size,
                  bias=bias, vocab_size=None, dropout=dropout) # start with model_args from command line
if init_from == 'scratch':
    print("Initializing a new model from scratch")
    if meta_vocab_size is None:
        print("defaulting to vocab_size of GPT-2 to 50304 (50257 rounded up for efficiency)")
    model_args['vocab_size'] = meta_vocab_size if meta_vocab_size is not None else 50304
    model = GPT(GPTConfig(**model_args))
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    with open(ckpt_config_path) as f:
        ckpt_args = json.load(f)
    # force these config attributes to be equal otherwise we can't even resume training;
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = ckpt_args[k]
    model = GPT(GPTConfig(**model_args))
    model.load_weights(ckpt_path)
    with open(train_state_path) as f:
        train_state = json.load(f)
    iter_num = train_state['iter_num']
    best_val_loss = train_state['best_val_loss']
elif init_from.startswith('gpt2'):
    print(f"Initializing from OpenAI GPT-2 weights: {init_from}")
    model = GPT.from_pretrained(init_from, dict(dropout=dropout))
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size']:
        model_args[k] = getattr(model.config, k)
else:
    raise ValueError(f"Unknown init_from: {init_from}")

# crop down the model block size if desired, using model surgery
if context_size < model.config.block_size:
    model.wpe.weight = model.wpe.weight[:context_size]
    model.config.block_size = context_size
    model_args['block_size'] = context_size

model.update(tree_map(lambda p: p.astype(getattr(mx, d_type)), model.parameters()))
mx.eval(model.parameters())
print(f"number of parameters: {model.num_params() / 1e6:.2f}M")

# optimizer
schedule = lr_schedule(learning_rate, min_lr, warmup_iters, lr_decay_iters)
optimizer = configure_optimizer(schedule, weight_decay, [beta1, beta2])
optimizer.init(model.trainable_parameters())
if init_from == 'resume':
    optimizer.state = tree_unflatten(list(mx.load(optimizer_path).items()))
mx.eval(optimizer.state)


def loss_fn(model, x, y):
    logits, _ = model(x)
    return nn.losses.cross_entropy(logits, y, reduction='mean')

loss_and_grad_fn = nn.value_and_grad(model, loss_fn)

# mx.random.state is part of the state so that dropout draws fresh randomness inside compiled functions
state = [model.state, optimizer.state, mx.random.state]

def _micro_step(x, y):
    return loss_and_grad_fn(model, x, y)

def _update(grads):
    if grad_clip != 0.0:
        grads, _ = optim.clip_grad_norm(grads, grad_clip)
    optimizer.update(model, grads)

def _eval_loss(x, y):
    return loss_fn(model, x, y)

if compile:
    micro_step = partial(mx.compile, inputs=state, outputs=state)(_micro_step)
    update = partial(mx.compile, inputs=state, outputs=state)(_update)
    eval_loss = partial(mx.compile, inputs=state, outputs=state)(_eval_loss)
else:
    micro_step, update, eval_loss = _micro_step, _update, _eval_loss


def estimate_loss():
    # average the loss over eval_iters batches for each split, with dropout off
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = []
        for _ in range(eval_iters):
            losses.append(eval_loss(*get_batch(split)))
        out[split] = mx.stack(losses).mean().item()
    model.train()
    return out


def save_checkpoint():
    print(f"saving checkpoint to {out_dir}")
    model.save_weights(ckpt_path)
    with open(ckpt_config_path, 'w') as f:
        json.dump(model_args, f, indent=2)
    mx.save_safetensors(optimizer_path, dict(tree_flatten(optimizer.state)))
    with open(train_state_path, 'w') as f:
        json.dump({'iter_num': iter_num, 'best_val_loss': best_val_loss, 'config': config}, f, indent=2)


writer = None
if tensorboard_log:
    try:
        from tboard_utils import get_tensorboard, init_tensorboard
        init_tensorboard(os.path.join(out_dir, 'tboard_log'))
        writer = get_tensorboard()
    except ImportError:
        print("tensorboardX not installed, tensorboard logging disabled")


def log_scalars(values, step, prefix):
    if writer is not None:
        for k, v in values.items():
            writer.add_scalar(f'{prefix}/{k}', v, step)


# training loop
model.train()
X, Y = get_batch('train') # fetch the very first batch
t0 = time.perf_counter()
local_iter_num = 0 # number of iterations in the lifetime of this process
while True:
    lr = schedule(mx.array(iter_num)).item()

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        log_scalars({'train_loss': losses['train'], 'val_loss': losses['val'], 'lr': lr}, iter_num, 'eval')
        if losses['val'] < best_val_loss or always_save_checkpoint:
            best_val_loss = min(best_val_loss, losses['val'])
            if iter_num > 0:
                save_checkpoint()
    if iter_num == 0 and eval_only:
        break

    # forward backward update, with gradient accumulation to simulate a larger batch size;
    # every micro step gets a fresh batch
    accumulated_grads = None
    accumulated_loss = mx.array(0.0)
    for micro_step_i in range(gradient_accumulation_steps):
        loss, grads = micro_step(X, Y)
        X, Y = get_batch('train') # fetch the next batch while the GPU works on this one
        grads = tree_map(lambda g: g / gradient_accumulation_steps, grads)
        accumulated_grads = grads if accumulated_grads is None else tree_map(mx.add, accumulated_grads, grads)
        accumulated_loss = accumulated_loss + loss / gradient_accumulation_steps
        mx.eval(accumulated_grads, accumulated_loss)
    update(accumulated_grads)
    mx.eval(state)

    # timing and logging
    t1 = time.perf_counter()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        lossf = accumulated_loss.item()
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, "
              f"tok/sec {tokens_per_iter / dt:,.0f}, lr {lr:.2e}")
        log_scalars({'loss': lossf, 'lr': lr}, iter_num, 'train')
    iter_num += 1
    local_iter_num += 1

    # termination conditions
    if iter_num > num_iters:
        break
