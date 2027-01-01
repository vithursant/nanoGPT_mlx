import os
import sys

import mlx.core as mx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GPT, GPTConfig  # noqa: E402


def small_model(**kw):
    mx.random.seed(0)
    args = dict(block_size=32, vocab_size=101, n_layer=2, n_head=4, n_embd=64, bias=True, dropout=0.0)
    args.update(kw)
    model = GPT(GPTConfig(**args))
    model.eval()
    return model


@pytest.mark.parametrize("dropout,training", [(0.0, False), (0.2, True)])
def test_causal(dropout, training):
    # changing the last token must not change the logits at any earlier position
    model = small_model(dropout=dropout)
    model.train(training)
    x = mx.random.randint(0, 101, (2, 16))
    y = mx.concatenate([x[:, :-1], (x[:, -1:] + 1) % 101], axis=1)
    if training:
        # drop dropout randomness from the comparison by reusing the same seed
        mx.random.seed(1); a, _ = model(x)
        mx.random.seed(1); b, _ = model(y)
    else:
        a, _ = model(x)
        b, _ = model(y)
    assert mx.abs(a[:, :-1] - b[:, :-1]).max().item() < 1e-5
    assert mx.abs(a[:, -1] - b[:, -1]).max().item() > 1e-3


def test_manual_attention_matches_fused():
    # the manual (dropout) path with p=0 must match the fused kernel
    model = small_model(dropout=0.0)
    x = mx.random.randint(0, 101, (2, 20))
    fused, _ = model(x)
    for block in model.transformer:
        block.attn.dropout = 1e-12  # forces the manual path; effectively no dropout
    model.train()
    for block in model.transformer:
        block.attn.attn_dropout.eval(); block.attn.resid_dropout.eval(); block.mlp.dropout.eval()
    model.drop.eval()
    manual, _ = model(x)
    assert mx.abs(fused - manual).max().item() < 1e-4


def test_kv_cache_matches_full_forward():
    model = small_model()
    x = mx.random.randint(0, 101, (1, 24))
    full, _ = model(x)
    logits, cache = model(x[:, :10])
    outs = [logits]
    for t in range(10, 24):
        logits, cache = model(x[:, t:t + 1], cache=cache)
        outs.append(logits)
    inc = mx.concatenate(outs, axis=1)
    # GPU matmuls differ by ~1e-3 between sequence lengths; on the CPU the two agree to ~1e-7
    assert mx.abs(full - inc).max().item() < 2e-3
    # a multi-token chunk on top of a cache
    _, c1 = model(x[:, :8])
    l2, _ = model(x[:, 8:24], cache=c1)
    assert mx.abs(full[:, 8:] - l2).max().item() < 2e-3


def test_weight_tying_and_param_count():
    model = small_model(bias=False)
    c = model.config
    per_block = 12 * c.n_embd ** 2 + 2 * c.n_embd  # attn + mlp weights, two LayerNorm scales
    expected = c.vocab_size * c.n_embd + c.n_layer * per_block + c.n_embd
    assert model.num_params() == expected


def test_top_k_and_greedy():
    logits = mx.array([[0.0, 5.0, 1.0, 4.0, -2.0]])
    assert GPT.sample_next(logits, temperature=0.0).item() == 1
    samples = {GPT.sample_next(logits, temperature=1.0, top_k=2).item() for _ in range(200)}
    assert samples <= {1, 3} and samples == {1, 3}


def test_generate_keeps_prompt_and_crops_context():
    model = small_model(block_size=16)
    prompt = mx.array([[5, 6, 7]], dtype=mx.int32)
    out = model.generate(prompt, max_new_tokens=30, temperature=0.0)
    assert out.shape == (1, 33)
    assert out[0, :3].tolist() == [5, 6, 7]
    # greedy decoding with the cache must match greedy decoding without it while the context fits
    tokens = prompt
    for _ in range(13):
        logits, _ = model(tokens)
        tokens = mx.concatenate([tokens, mx.argmax(logits[:, -1], axis=-1)[:, None].astype(tokens.dtype)], axis=1)
    assert out[0, :16].tolist() == tokens[0].tolist()
