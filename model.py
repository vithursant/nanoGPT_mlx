"""
Full definition of a GPT language model in MLX, following nanoGPT's model.py.

References:
1) the official GPT-2 TensorFlow implementation released by OpenAI:
https://github.com/openai/gpt-2/blob/master/src/model.py
2) nanoGPT by Andrej Karpathy:
https://github.com/karpathy/nanoGPT/blob/master/model.py
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map_with_path


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50304 # GPT-2 vocab_size of 50257, padded up to nearest multiple of 64 for efficiency
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0
    bias: bool = True # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster


def causal_mask(T_q: int, T_kv: int, dtype=mx.float32):
    """Additive causal mask where query i (the last T_q positions) may attend to keys 0..T_kv-T_q+i."""
    return mx.triu(mx.full((T_q, T_kv), -mx.inf, dtype=dtype), k=T_kv - T_q + 1)


class CausalSelfAttention(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout

    def __call__(self, x, cache=None):
        B, T, C = x.shape # batch size, sequence length, embedding dimensionality (n_embd)
        hs = C // self.n_head

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        q, k, v = mx.split(self.c_attn(x), 3, axis=-1)
        q = q.reshape(B, T, self.n_head, hs).transpose(0, 2, 1, 3) # (B, nh, T, hs)
        k = k.reshape(B, T, self.n_head, hs).transpose(0, 2, 1, 3) # (B, nh, T, hs)
        v = v.reshape(B, T, self.n_head, hs).transpose(0, 2, 1, 3) # (B, nh, T, hs)

        if cache is not None:
            k_cache, v_cache = cache
            k = mx.concatenate([k_cache, k], axis=2)
            v = mx.concatenate([v_cache, v], axis=2)

        scale = 1.0 / math.sqrt(hs)
        if self.training and self.dropout > 0.0:
            # manual implementation of attention, needed for attention dropout
            att = (q * scale) @ k.transpose(0, 1, 3, 2) # (B, nh, T, T_kv)
            att = att + causal_mask(T, k.shape[2], att.dtype)
            att = mx.softmax(att.astype(mx.float32), axis=-1).astype(q.dtype)
            att = self.attn_dropout(att)
            y = att @ v # (B, nh, T, T_kv) x (B, nh, T_kv, hs) -> (B, nh, T, hs)
        else:
            # fused attention kernel; "causal" aligns the mask to the last T_kv keys
            y = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask="causal" if T > 1 else None
            )
        y = y.transpose(0, 2, 1, 3).reshape(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y, (k, v)


class MLP(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc    = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu    = nn.GELU(approx="precise") # tanh approximation, as in GPT-2
        self.c_proj  = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def __call__(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def __call__(self, x, cache=None):
        att, cache = self.attn(self.ln_1(x), cache)
        x = x + att
        x = x + self.mlp(self.ln_2(x))
        return x, cache


class GPT(nn.Module):

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.transformer = [Block(config) for _ in range(config.n_layer)]
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        # the output projection is tied to the token embedding (self.wte.as_linear), as in GPT-2 and nanoGPT

        self._init_weights()

    def _init_weights(self):
        # GPT-2 / nanoGPT init: N(0, 0.02) for weights, zeros for biases, ones for LayerNorm scales,
        # and a scaled N(0, 0.02 / sqrt(2 * n_layer)) for the residual projections
        std = 0.02
        proj_std = 0.02 / math.sqrt(2 * self.config.n_layer)

        def init(path, p):
            if path.endswith("bias"):
                return mx.zeros_like(p)
            if ".ln_" in path or path.startswith("ln_"):
                return mx.ones_like(p)
            s = proj_std if path.endswith("c_proj.weight") else std
            return mx.random.normal(p.shape, dtype=p.dtype) * s

        self.update(tree_map_with_path(init, self.parameters()))

    def num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.size for _, p in tree_flatten(self.parameters()))
        if non_embedding:
            n_params -= self.wpe.weight.size
        return n_params

    def __call__(self, idx, cache=None):
        """
        idx: (B, T) integer token ids. cache: optional list of per-layer (k, v) from a previous call.
        Returns (logits of shape (B, T, vocab_size), new per-layer cache).
        """
        B, T = idx.shape
        offset = 0 if cache is None else cache[0][0].shape[2]
        assert offset + T <= self.config.block_size, (
            f"Cannot forward sequence of length {offset + T}, block size is only {self.config.block_size}"
        )
        pos = mx.arange(offset, offset + T)

        tok_emb = self.wte(idx) # token embeddings of shape (B, T, n_embd)
        pos_emb = self.wpe(pos) # position embeddings of shape (T, n_embd)
        x = self.drop(tok_emb + pos_emb)

        new_cache = []
        for i, block in enumerate(self.transformer):
            x, layer_cache = block(x, None if cache is None else cache[i])
            new_cache.append(layer_cache)
        x = self.ln_f(x)
        logits = self.wte.as_linear(x)
        return logits, new_cache

    @staticmethod
    def sample_next(logits, temperature=1.0, top_k=None):
        """Sample token ids of shape (B,) from logits of shape (B, vocab_size)."""
        if temperature == 0.0:
            return mx.argmax(logits, axis=-1)
        logits = logits.astype(mx.float32) / temperature
        if top_k is not None and top_k < logits.shape[-1]:
            # keep only the top_k most likely tokens
            kth = mx.topk(logits, top_k, axis=-1).min(axis=-1, keepdims=True)
            logits = mx.where(logits < kth, -mx.inf, logits)
        return mx.random.categorical(logits, axis=-1)

    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Take a conditioning sequence of indices idx (shape (B, T)) and complete the sequence
        max_new_tokens times, feeding the predictions back into the model each time.
        Uses a KV cache; once the context reaches block_size it is cropped and recomputed,
        the same behavior as nanoGPT. Call model.eval() first so dropout is off.
        """
        block_size = self.config.block_size
        tokens = idx
        next_input = idx[:, -block_size:]
        cache = None
        for _ in range(max_new_tokens):
            if cache is not None and cache[0][0].shape[2] + next_input.shape[1] > block_size:
                # the context is full: crop it to the last block_size tokens and start over
                cache = None
                next_input = tokens[:, -block_size:]
            logits, cache = self(next_input, cache=cache)
            next_token = self.sample_next(logits[:, -1, :], temperature, top_k)
            next_input = next_token[:, None].astype(tokens.dtype)
            tokens = mx.concatenate([tokens, next_input], axis=1)
            mx.eval(tokens, cache)
        return tokens

    @classmethod
    def from_pretrained(cls, model_type, override_args=None):
        """Load OpenAI GPT-2 weights (gpt2, gpt2-medium, gpt2-large, gpt2-xl) from the Hugging Face Hub."""
        assert model_type in {"gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"}
        override_args = override_args or {}
        # only dropout can be overridden, see nanoGPT
        assert all(k == "dropout" for k in override_args)
        from huggingface_hub import hf_hub_download

        print(f"loading weights from pretrained gpt: {model_type}")
        config_args = {
            "gpt2":        dict(n_layer=12, n_head=12, n_embd=768),  # 124M params
            "gpt2-medium": dict(n_layer=24, n_head=16, n_embd=1024), # 350M params
            "gpt2-large":  dict(n_layer=36, n_head=20, n_embd=1280), # 774M params
            "gpt2-xl":     dict(n_layer=48, n_head=25, n_embd=1600), # 1558M params
        }[model_type]
        config_args.update(vocab_size=50257, block_size=1024, bias=True)
        config_args.update(override_args)
        model = cls(GPTConfig(**config_args))

        path = hf_hub_download(f"openai-community/{model_type}", "model.safetensors")
        hf = mx.load(path)
        # OpenAI checkpoints use a Conv1D module, so these weights are stored as (in, out)
        transposed = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")
        weights = {}
        for k, v in hf.items():
            k = k.removeprefix("transformer.")
            if k.endswith(".attn.bias") or k.endswith(".attn.masked_bias") or k == "lm_head.weight":
                continue # causal-mask buffers, and the lm_head, which is tied to wte
            if k.endswith(transposed):
                v = v.T
            if k.startswith("h."):
                k = "transformer." + k[2:]
            weights[k] = v
        model.load_weights(list(weights.items()), strict=True)
        mx.eval(model.parameters())
        return model
