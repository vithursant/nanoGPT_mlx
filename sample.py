"""
Sample from a trained model.

$ python sample.py --out_dir=gpt2_shakespeare_pretrain
$ python sample.py --init_from=gpt2 --start="What is the answer to life, the universe, and everything?"
"""

import json
import os
import time

import mlx.core as mx
import tiktoken

from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
init_from = 'resume' # either 'resume' (from an out_dir) or a gpt2 variant (e.g. 'gpt2-xl')
out_dir = 'gpt2_shakespeare_pretrain' # ignored if init_from is not 'resume'
start = "\n" # or "<|endoftext|>" or etc. Can also specify a file, use as: "FILE:prompt.txt"
num_samples = 10 # number of samples to draw
max_new_tokens = 256 # number of tokens generated in each sample
temperature = 0.8 # 1.0 = no change, < 1.0 = less random, > 1.0 = more random, in predictions
top_k = 200 # retain only the top_k most likely tokens, clamp others to have 0 probability
seed = 1337
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

mx.random.seed(seed)

# model
if init_from == 'resume':
    # init from a model saved in a specific directory
    with open(os.path.join(out_dir, 'config.json')) as f:
        model_args = json.load(f)
    model_args['dropout'] = 0.0
    model = GPT(GPTConfig(**model_args))
    model.load_weights(os.path.join(out_dir, 'ckpt.safetensors'))
elif init_from.startswith('gpt2'):
    # init from a given GPT-2 model
    model = GPT.from_pretrained(init_from, dict(dropout=0.0))
else:
    raise ValueError(f"Unknown init_from: {init_from}")
model.eval()
mx.eval(model.parameters())
print(f"Loaded model with {model.num_params() / 1e6:.2f}M parameters")

# ok let's assume gpt-2 encodings by default
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
decode = lambda l: enc.decode(l)

# encode the beginning of the prompt
if start.startswith('FILE:'):
    with open(start[5:], 'r', encoding='utf-8') as f:
        start = f.read()
start_ids = encode(start)
x = mx.array([start_ids], dtype=mx.int32)

# run generation
t0 = time.perf_counter()
for k in range(num_samples):
    y = model.generate(x, max_new_tokens, temperature=temperature, top_k=top_k)
    print(decode(y[0].tolist()))
    print('---------------')
dt = time.perf_counter() - t0
print(f"generated {num_samples * max_new_tokens} tokens in {dt:.1f}s "
      f"({num_samples * max_new_tokens / dt:.1f} tok/s)")
