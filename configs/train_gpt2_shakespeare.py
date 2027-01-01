# train a miniature GPT on tiny shakespeare, tokenized with the GPT-2 BPE
# good for debugging and playing on macbooks and such

out_dir = 'gpt2_shakespeare_pretrain'
eval_interval = 50 # keep frequent because we'll overfit
eval_iters = 200
log_interval = 10 # don't print too too often

# we expect to overfit on this small dataset, so only save when val improves
always_save_checkpoint = False

dataset = 'shakespeare'
gradient_accumulation_steps = 16
batch_size = 4
context_size = 256 # context of up to 256 previous tokens

# baby GPT model :)
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3 # with baby networks can afford to go a bit higher
# tiny shakespeare is only ~300K BPE tokens, so this model overfits after a few hundred iterations
num_iters = 600
lr_decay_iters = 600 # make equal to num_iters usually
min_lr = 1e-4 # learning_rate / 10 usually
beta2 = 0.99 # make a bit bigger because number of tokens per iter is small
warmup_iters = 100
