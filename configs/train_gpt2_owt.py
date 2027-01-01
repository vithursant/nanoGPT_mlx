# config for training GPT-2 (124M) on OpenWebText

out_dir = 'gpt2_openwebtext_pretrain'

# these make the total batch size be ~0.5M
# 4 batch size * 1024 block size * 128 gradaccum = 524,288
# a micro-batch of 4 peaks at ~17GB; on a Mac with less memory, lower batch_size
# and raise gradient_accumulation_steps to keep the same total batch size
batch_size = 4
context_size = 1024
gradient_accumulation_steps = 128

# this makes total number of tokens be 2.47B following Chinchilla optimal scaling (20 tpp).
num_iters = 4715
lr_decay_iters = 4715
warmup_iters = 471

# eval stuff
eval_interval = 250
eval_iters = 200
log_interval = 10

# weight decay
weight_decay = 1e-1
