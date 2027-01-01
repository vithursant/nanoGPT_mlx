# `nanoGPT_mlx`

A port of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) in Apple's machine learning framework, [MLX](https://github.com/ml-explore/mlx).

Train OpenAI's GPT-2 models or custom GPT-style models from scratch, finetune them, or sample from OpenAI's pretrained GPT-2 checkpoints, all on your Mac's GPU!

## install

With a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda env create -f environment.yaml
conda activate apple_mlx
```

MLX also runs on Linux with an NVIDIA GPU: install `mlx[cuda12]` in place of `mlx`. If no CUDA toolkit is installed, also `pip install nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12` and point `CUDA_HOME` at a directory whose `include/` holds both packages' headers.

Dependencies:
- [mlx](https://ml-explore.github.io/mlx/build/html/index.html) >= 0.29
- [numpy](https://numpy.org/install/)
- `tiktoken` for OpenAI's fast BPE code
- `huggingface_hub` to download OpenAI's GPT-2 checkpoints
- `datasets` for huggingface datasets (if you want to download + preprocess OpenWebText)
- `tensorboardX` for optional logging
- `tqdm` for progress bars

## quick start

Prepare the tiny shakespeare dataset, tokenized with the GPT-2 BPE like nanoGPT's `shakespeare` dataset. This will create a `train.bin` and `val.bin` in that data directory.
```bash
python data/shakespeare/prepare.py
```

Now, let's train a "baby GPT" model on your Mac's GPU:
```bash
python train.py configs/train_gpt2_shakespeare.py
```

This trains a 6-layer, 6-head, 384-dim model (30M parameters, most of them in the 50K-token embedding) with a context of 256 tokens. On an M5 Max it runs at about 58K tokens/second and finishes 600 iterations in under 4 minutes (an RTX 5090 with MLX's CUDA backend does about 185K tokens/second). The best validation loss is 4.80 at iteration 350, after which the model starts to overfit: tiny shakespeare is only about 300K BPE tokens.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/shakespeare_loss_dark.png">
  <img alt="Train and val loss. From scratch, val loss falls from 10.84 to a best of 4.80 at iteration 350 while train loss keeps falling to 2.93. Finetuning GPT-2, val loss falls from 3.98 to 3.34 in 20 iterations." src="assets/shakespeare_loss_light.png">
</picture>

The curves show the loss on 200 train and 200 val batches at each eval, with dropout off. To redraw them from your own runs, save the output of `train.py` and run `python assets/plot_loss.py scratch.log finetune.log`. Only the best checkpoint is written to `gpt2_shakespeare_pretrain/`.

Once the training finishes we can sample from the best model by pointing the sampling script at this directory:
```bash
python sample.py --out_dir=gpt2_shakespeare_pretrain
```

## sampling from OpenAI's GPT-2

`sample.py` can also load the OpenAI GPT-2 checkpoints (`gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`) from the Hugging Face Hub:
```bash
python sample.py --init_from=gpt2-xl --start="What is the answer to life, the universe, and everything?" --num_samples=5 --max_new_tokens=100
```

The MLX model reproduces the Hugging Face `transformers` GPT-2 logits to within 2e-4 (on a logit scale of about 160), with the same loss on a test sentence.

## finetuning

Finetuning starts from a GPT-2 checkpoint and trains with a small, constant learning rate:
```bash
python train.py configs/finetune_shakespeare.py
python sample.py --out_dir=gpt2_shakespeare_finetune
```

Starting from GPT-2 (124M), the shakespeare val loss goes from 3.98 to 3.34 in 20 iterations.

## openwebtext

To train a GPT-2 model on OpenWebText similar to nanoGPT, first prepare the dataset (about 54GB in the Hugging Face cache and 17GB of tokens):
```bash
python data/openwebtext/prepare.py
```

Then, train a 124M GPT-2 model on your Mac's GPU:
```bash
python train.py configs/train_gpt2_owt.py
```

## training details

- Every micro-step of gradient accumulation draws a fresh batch, so `batch_size * gradient_accumulation_steps * context_size` tokens go into each optimizer step.
- The training step is compiled with `mx.compile`; pass `--compile=False` to turn that off.
- AdamW uses bias correction, as in PyTorch, and applies weight decay only to matmul weights and embeddings, not to biases and LayerNorm scales. Gradients are clipped to norm 1.0 (`grad_clip`).
- The learning rate warms up linearly and then follows a cosine decay to `min_lr`, as in nanoGPT.
- The loss on `eval_iters` train and val batches is measured every `eval_interval` steps with dropout off. A checkpoint is written when the val loss improves (or at every eval with `--always_save_checkpoint=True`).
- `--init_from=resume` continues training from the checkpoint in `out_dir`, including the optimizer state.
- Attention uses `mx.fast.scaled_dot_product_attention` with a causal mask, except in training with dropout, which needs the explicit attention matrix.
- The output projection is tied to the token embedding, as in GPT-2.
- Sampling uses a KV cache.

## tests

```bash
python -m pytest tests
```

## todos
- [x] disable weight decay on non-decay params in optimizer
- [ ] add mixed-precision (bfloat16) training
- [ ] integrate Eleuther Eval
- [x] add checkpoint conversion for loading pre-trained HF models
- [x] add saving and loading pre-trained MLX models
- [x] enable finetuning models from pre-trained checkpoints
- [x] enable inference with pre-trained models

## acknowledgements
Thank you [Andrej Karpathy](https://github.com/karpathy) for creating the nanoGPT codebase. It's been awesome for quick prototyping!
