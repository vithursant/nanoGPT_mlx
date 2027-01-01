# finetune OpenAI's GPT-2 (124M) on tiny shakespeare

out_dir = 'gpt2_shakespeare_finetune'
eval_interval = 5
eval_iters = 40
log_interval = 1
always_save_checkpoint = False

dataset = 'shakespeare'
init_from = 'gpt2' # or gpt2-medium, gpt2-large, gpt2-xl

# 32,768 tokens per iteration; shakespeare has 301,966 tokens, so 1 epoch ~= 9.2 iters
# batch_size = 1 keeps the peak memory of GPT-2 (124M) at a 1024 context around 6GB
batch_size = 1
gradient_accumulation_steps = 32
context_size = 1024
num_iters = 20

# finetune at constant LR
learning_rate = 3e-5
min_lr = 3e-5
warmup_iters = 0
weight_decay = 0.0
dropout = 0.1
