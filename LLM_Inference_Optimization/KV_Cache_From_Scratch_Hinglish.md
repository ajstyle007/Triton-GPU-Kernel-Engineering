# KV Cache --- From Scratch (Beginner-Friendly Hinglish)

> Project: `LLM_Inference_Optimization`\
> Hardware: NVIDIA RTX 2050 (4 GB VRAM)\
> Framework: PyTorch\
> Purpose: Understand, implement, verify, and optimize KV Cache in a
> tiny decoder-only Transformer.

------------------------------------------------------------------------

## 0. Why are we studying KV Cache?

Humne apne Tiny Transformer mein autoregressive generation implement ki.
Model ek time par ek naya token predict karta hai.

Our benchmark so far:

  Metric                  Naive generation    Dynamic KV Cache
  -------------------- ------------------- -------------------
  Prompt tokens                          8                   8
  New tokens                            32                  32
  Average total time             87.245 ms           74.019 ms
  Throughput             366.78 tokens/sec   432.32 tokens/sec
  Speedup                           1.000x              1.179x
  Output                              Same                Same

The cached implementation was about 15.16% lower in total latency for
this particular experiment. These are measurements for our tiny model
and current implementation, not a universal guarantee.

**Main question:** Why does saving some tensors make token generation
faster?

To answer this, start from how generation and attention work.

------------------------------------------------------------------------

# Part 1 --- Autoregressive generation

## 1. What does autoregressive mean?

Autoregressive generation means:

1.  Model receives existing tokens.
2.  It predicts the next token.
3.  That predicted token is appended to the sequence.
4.  Model predicts another token using the expanded sequence.
5.  This repeats until we have enough tokens.

Suppose the prompt is:

``` text
I love machine
```

For illustration, imagine its token IDs are:

``` text
[11, 25, 48]
```

The model predicts one next token, for example:

``` text
learning
```

Now the sequence becomes:

``` text
[11, 25, 48, 72]
```

Then it predicts the next token using all four tokens.

This is called **autoregressive generation**.

## 2. What does the naive implementation do?

Our original generation method:

``` python
@torch.no_grad()
def generate(self, input_ids, max_new_tokens=10):
    self.eval()

    for _ in range(max_new_tokens):
        context = input_ids[:, -self.max_seq_len:]

        logits = self(context)
        next_token_logits = logits[:, -1, :]

        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

    return input_ids
```

Important line:

``` python
logits = self(context)
```

Every iteration sends the complete available context through the
Transformer again.

Example with an 8-token prompt and 4 generated tokens:

  Generation step     Tokens passed to model
  ----------------- ------------------------
  Predict token 1                          8
  Predict token 2                          9
  Predict token 3                         10
  Predict token 4                         11

For 32 generated tokens and an 8-token prompt:

``` text
8 + 9 + 10 + ... + 39 = 752
```

So, across generation steps, 752 token positions are processed by the
model.

This does **not** mean all 752 positions are unique. Most are old tokens
being processed repeatedly.

That repeated work is what KV Cache aims to reduce.

------------------------------------------------------------------------

# Part 2 --- Understand Q, K, and V

## 3. What are Q, K, and V?

In a Transformer attention layer, each input token is projected into
three representations:

-   **Q --- Query:** What information is this token looking for?
-   **K --- Key:** What information does this token offer, or how can it
    be matched?
-   **V --- Value:** What information should be passed along if this
    token is attended to?

These are learned vector representations. The question-and-answer
analogy is only an intuition; mathematically, they are vectors used in
attention.

For an input matrix `X`:

``` text
Q = X @ Wq
K = X @ Wk
V = X @ Wv
```

`Wq`, `Wk`, and `Wv` are learned projection matrices.

Attention calculates similarity between queries and keys, then uses the
resulting weights to combine values.

The standard scaled dot-product attention formula is:

\[ Attention(Q,K,V) =
softmax`\left`{=tex}(`\frac{QK^T}{\sqrt{d_k}}`{=tex} + M`\right`{=tex})V
\]

Where:

-   `Q @ K.T` calculates query-key similarity.
-   `d_k` is the key vector dimension.
-   Division by `sqrt(d_k)` scales the scores.
-   `M` is an attention mask. In causal attention it prevents a token
    from looking at future tokens.
-   `softmax` converts scores into weights.
-   The weights combine the V vectors.

## 4. Why do we need a causal mask?

A decoder-only language model must not use future tokens when predicting
the current token.

For a sequence of four tokens, the allowed attention pattern is:

``` text
             Key positions
             1  2  3  4
Query 1      ✓  X  X  X
Query 2      ✓  ✓  X  X
Query 3      ✓  ✓  ✓  X
Query 4      ✓  ✓  ✓  ✓
```

This is called a causal or autoregressive mask.

The model can attend to the current token and previous tokens, but not
future tokens.

------------------------------------------------------------------------

# Part 3 --- The key observation behind KV Cache

## 5. What changes when we generate one new token?

Suppose the prompt contains:

``` text
Token A, Token B, Token C
```

The model processes these tokens and calculates their Q, K, and V
representations.

When the next token D is generated, the next forward pass receives:

``` text
Token A, Token B, Token C, Token D
```

In naive generation, the model calculates K and V for A, B, and C again,
even though their representations have not changed.

Why can they be reused?

Because during ordinary causal generation:

-   The previous token IDs do not change.
-   The model weights do not change.
-   The representations of previous positions do not change between
    generation steps.
-   Therefore, their already calculated K and V can be reused.

The new token needs its own Q, K, and V. Its query attends to the cached
keys and uses the cached values.

**This is the central idea of KV Cache: store previously computed Key
and Value tensors so they do not need to be calculated again.**

KV Cache does not normally store Q because old queries are not needed to
calculate the next token's attention output.

## 6. Visual example

Imagine the prompt has three tokens.

### Prefill

The model processes all three prompt tokens:

``` text
Input:       A   B   C
              \  |  /
               Q K V
```

The K and V representations are saved:

``` text
K Cache:     K_A K_B K_C
V Cache:     V_A V_B V_C
```

### First decode step

The model predicts token D. To process D, it calculates only D's new Q,
K, and V.

``` text
New token: D

New Q: Q_D
New K: K_D
New V: V_D
```

Append its K and V to the cache:

``` text
K Cache: K_A K_B K_C K_D
V Cache: V_A V_B V_C V_D
```

The new query `Q_D` attends to all four keys and combines all four
values.

### Next decode step

For token E, we calculate only E's new Q, K, and V:

``` text
K Cache: K_A K_B K_C K_D K_E
V Cache: V_A V_B V_C V_D V_E
```

The old K/V tensors are reused.

------------------------------------------------------------------------

# Part 4 --- Prefill and Decode

## 7. What is Prefill?

**Prefill** is the first stage.

The model receives the entire prompt at once.

Example:

``` text
Prompt length = 8

Input shape:
[batch=1, sequence=8]
```

Each Transformer layer calculates K and V for all 8 prompt positions and
stores them in its cache.

The model also calculates logits. The final prompt position's logits are
used to predict the first new token.

So, prefill:

-   Processes the complete prompt.
-   Creates the initial K/V cache.
-   Predicts the first new token.

## 8. What is Decode?

**Decode** is the repeated next-token generation stage.

After prefill, we have the first generated token. To predict the
following token:

-   Send only the newly generated token through the model.
-   Calculate its Q, K, and V.
-   Append its K/V to the cache.
-   Let its Q attend to all valid cached K/V positions.
-   Predict the next token.

Example:

``` text
Prefill:
Input tokens = 8
Cache length = 8

Decode 1:
Input tokens = 1
Cache length = 9

Decode 2:
Input tokens = 1
Cache length = 10

Decode 3:
Input tokens = 1
Cache length = 11
```

This is why cached generation does not need to pass the full token
sequence through the Transformer on every decode step.

------------------------------------------------------------------------

# Part 5 --- How KV Cache works in our project

## 9. Our model configuration

Our tiny model has:

  Parameter                    Value
  -------------------------- -------
  Vocabulary size              1,000
  Hidden dimension               128
  Transformer layers               2
  Attention heads                  4
  Head dimension                  32
  Maximum sequence length        128
  Batch size in experiment         1

The relationship is:

\[ head_dim = `\frac{hidden\_dim}{num\_heads}`{=tex} =
`\frac{128}{4}`{=tex} = 32 \]

The K and V tensors for each layer have shape:

``` text
[batch, heads, sequence_length, head_dim]
```

For an 8-token prompt:

``` text
[1, 4, 8, 32]
```

Each Transformer layer has its own K and V cache. Since our model has
two layers, there are two K/V pairs.

Our test output confirmed:

``` text
Layer 0:
K = [1, 4, 8, 32]
V = [1, 4, 8, 32]

Layer 1:
K = [1, 4, 8, 32]
V = [1, 4, 8, 32]
```

## 10. Why does each layer need a separate cache?

Each Transformer layer has its own attention projection weights.

Layer 0 calculates its own K/V representations. Layer 1 receives the
output of Layer 0 and calculates different K/V representations.

Therefore, we cannot use one layer's K/V cache as another layer's cache.

Conceptually:

``` text
Prompt
  |
  v
Transformer Layer 0 ----> K0, V0 cache
  |
  v
Transformer Layer 1 ----> K1, V1 cache
  |
  v
Final Norm + LM Head
  |
  v
Logits
```

The `past_key_values` object is a list:

``` python
past_key_values = [
    (layer0_key, layer0_value),
    (layer1_key, layer1_value),
]
```

For a model with N layers, it contains N pairs.

------------------------------------------------------------------------

# Part 6 --- Our Dynamic KV Cache implementation

## 11. RoPE position offset

Our model uses Rotary Positional Embeddings (RoPE).

RoPE rotates Q and K based on token position. During cached decoding,
the new token must use its actual position in the complete sequence.

For example:

``` text
Prompt positions: 0, 1, 2, 3, 4, 5, 6, 7
Next token:       position 8
Following token:  position 9
```

If we always apply RoPE starting from position zero, cached decoding
will use incorrect positions.

Our updated `models/rope.py` forward method:

``` python
def forward(self, x, position_offset=0):
    seq_len = x.shape[-2]

    cos = self.cos_cached[
        position_offset:position_offset + seq_len
    ].unsqueeze(0).unsqueeze(0)

    sin = self.sin_cached[
        position_offset:position_offset + seq_len
    ].unsqueeze(0).unsqueeze(0)

    x1 = x[..., :self.head_dim // 2]
    x2 = x[..., self.head_dim // 2:]

    rotated = torch.cat([-x2, x1], dim=-1)

    return x * cos + rotated * sin
```

Explanation:

-   `position_offset` tells RoPE where the new input begins in the full
    sequence.
-   `seq_len` tells it how many positions to process.
-   The cosine and sine values are selected for those absolute
    positions.
-   Q and K are rotated using the correct positions.

During prefill, `position_offset=0`.

During decode, `position_offset` equals the number of tokens already
stored in the cache.

------------------------------------------------------------------------

## 12. Dynamic cache in attention

Our dynamic-cache attention implementation:

``` python
def forward(self, x, past_key_value=None, use_cache=False):
    B, S, D = x.shape

    qkv = self.qkv_proj(x)
    q, k, v = qkv.chunk(3, dim=-1)

    q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
    k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
    v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)

    past_len = (
        0 if past_key_value is None
        else past_key_value[0].shape[2]
    )

    q = self.rope(q, position_offset=past_len)
    k = self.rope(k, position_offset=past_len)

    if past_key_value is not None:
        past_k, past_v = past_key_value
        k = torch.cat([past_k, k], dim=2)
        v = torch.cat([past_v, v], dim=2)

    is_causal = (past_key_value is None)

    out = F.scaled_dot_product_attention(
        q, k, v,
        is_causal=is_causal
    )

    out = out.transpose(1, 2).contiguous().view(B, S, D)
    out = self.out_proj(out)

    if use_cache:
        return out, (k, v)

    return out
```

This method assumes the following imports are already present:

``` python
import torch
import torch.nn as nn
import torch.nn.functional as F
```

### Understand the important lines

**A. Calculate Q, K, V**

``` python
qkv = self.qkv_proj(x)
q, k, v = qkv.chunk(3, dim=-1)
```

One projection produces the combined Q/K/V representation, then we split
it into three parts.

**B. Reshape into attention heads**

``` python
q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
```

The shape changes from:

``` text
[B, S, hidden_dim]
```

to:

``` text
[B, heads, S, head_dim]
```

**C. Find the next absolute position**

``` python
past_len = (
    0 if past_key_value is None
    else past_key_value[0].shape[2]
)
```

If no previous cache exists, the input starts at position zero.

Otherwise, the existing cache's sequence dimension tells us how many
positions are already stored.

**D. Apply RoPE**

``` python
q = self.rope(q, position_offset=past_len)
k = self.rope(k, position_offset=past_len)
```

The new Q and K receive the correct absolute position.

**E. Append the new K/V**

``` python
k = torch.cat([past_k, k], dim=2)
v = torch.cat([past_v, v], dim=2)
```

This is the dynamic cache operation.

It joins the old cache and new K/V along the sequence dimension.

Example:

``` text
Old K: [1, 4, 8, 32]
New K: [1, 4, 1, 32]

Combined K: [1, 4, 9, 32]
```

The same happens for V.

**F. Causal attention during prefill vs decode**

``` python
is_causal = (past_key_value is None)
```

During prefill, the model processes multiple prompt tokens together, so
causal masking is required.

During one-token decode, K/V contains only past and current positions.
Therefore, the query can attend to all cached positions and we use
`is_causal=False`.

Important: this implementation's decode path assumes the new input
contains one token. If we later support multi-token chunks with an
existing cache, we must use an offset-aware causal mask.

**G. Return updated cache**

``` python
if use_cache:
    return out, (k, v)
```

The attention layer returns its output and updated K/V pair.

------------------------------------------------------------------------

## 13. Pass cache through TransformerBlock

Our TransformerBlock must receive the old cache, pass it to attention,
and return the new cache.

``` python
def forward(self, x, past_key_value=None, use_cache=False):

    norm_x = self.attention_norm(x)

    if use_cache:
        attn_out, present_key_value = self.attention(
            norm_x,
            past_key_value=past_key_value,
            use_cache=True
        )
    else:
        attn_out = self.attention(norm_x)
        present_key_value = None

    x = x + attn_out

    x = x + self.mlp(self.mlp_norm(x))

    if use_cache:
        return x, present_key_value

    return x
```

Why is the cache returned?

Because the next generation step needs the updated K/V tensors.

The residual connections and MLP remain unchanged. KV Cache only changes
how attention receives and reuses K/V.

------------------------------------------------------------------------

## 14. Pass cache through TinyTransformer

Our model-level forward method:

``` python
def forward(self, input_ids, past_key_values=None, use_cache=False):

    B, S = input_ids.shape
    x = self.token_embedding(input_ids)

    presents = []

    for i, layer in enumerate(self.layers):

        past_key_value = (
            None if past_key_values is None
            else past_key_values[i]
        )

        if use_cache:
            x, present = layer(
                x,
                past_key_value=past_key_value,
                use_cache=True
            )
            presents.append(present)

        else:
            x = layer(x)

    x = self.final_norm(x)
    logits = self.lm_head(x)

    if use_cache:
        return logits, presents

    return logits
```

The model takes the cache pair belonging to each layer and passes it to
that layer.

After all layers finish, `presents` contains the updated cache for every
layer.

------------------------------------------------------------------------

## 15. Cached generation: Prefill + Decode

Our dynamic cached generation method:

``` python
@torch.no_grad()
def generate_cached(self, input_ids, max_new_tokens=10):
    self.eval()

    # PREFILL: Process the complete prompt once
    logits, past_key_values = self(
        input_ids,
        use_cache=True
    )

    for step in range(max_new_tokens):

        # Predict the next token
        next_token_logits = logits[:, -1, :]

        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

        # Do not calculate another decode step after final output token
        if step < max_new_tokens - 1:
            logits, past_key_values = self(
                next_token,
                past_key_values=past_key_values,
                use_cache=True
            )

    return input_ids
```

### Read this method as a story

1.  First, the complete prompt goes through the model.
2.  The model returns prompt logits and the initial K/V cache.
3.  The last prompt position's logits predict the first new token.
4.  That token is appended to the output sequence.
5.  The new token alone is passed to the model.
6.  The model uses the old cache and adds the new K/V.
7.  Its logits predict the following token.
8.  Repeat until the requested number of tokens is generated.

The final `if` avoids an unnecessary extra model call after the final
output token has already been selected.

------------------------------------------------------------------------

# Part 7 --- Why attention masking matters

## 16. Why is decode attention not causal in this implementation?

This is a subtle but very important point.

During prefill:

``` text
Query positions: 0, 1, 2, 3
Key positions:   0, 1, 2, 3
```

A causal mask is required because query position 0 must not see keys 1,
2, or 3.

During decode:

``` text
Query position: 8
Key positions:  0, 1, 2, 3, 4, 5, 6, 7, 8
```

The query is already the newest token. All keys in the cache are from
its past or current position.

Therefore, all cached keys are valid to attend to.

For this one-token decode case:

``` python
is_causal=False
```

is correct.

Do not blindly set `is_causal=True` for cached one-token decoding. In
PyTorch SDPA, a one-row causal mask can align the query with the start
of the key sequence, which is not the desired absolute-position mask for
a query at position 8.

------------------------------------------------------------------------

# Part 8 --- Verify correctness

## 17. Why compare cached logits against full-context logits?

A faster implementation is useless if it changes the model's answer
incorrectly.

We compare:

-   Reference: process the complete sequence from the beginning.
-   Cached: process the prompt once, then only new tokens while reusing
    K/V.

At each step, compare the logits for the latest token.

Our test:

``` python
import torch

from models.tiny_transformer import TinyTransformer

DEVICE = "cuda"

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

model = TinyTransformer().to(DEVICE)
model.eval()

prompt = torch.randint(0, 1000, (1, 8), device=DEVICE)

with torch.no_grad():
    cached_logits, past_key_values = model(
        prompt,
        use_cache=True
    )

    full_sequence = prompt.clone()
    max_error = 0.0

    for step in range(5):

        reference_logits = model(full_sequence)[:, -1, :]
        current_cached_logits = cached_logits[:, -1, :]

        error = (
            reference_logits - current_cached_logits
        ).abs().max().item()

        max_error = max(max_error, error)

        torch.testing.assert_close(
            current_cached_logits,
            reference_logits,
            rtol=1e-4,
            atol=1e-5
        )

        next_token = torch.argmax(
            current_cached_logits,
            dim=-1,
            keepdim=True
        )

        full_sequence = torch.cat(
            [full_sequence, next_token],
            dim=1
        )

        if step < 4:
            cached_logits, past_key_values = model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True
            )

print("KV Cache correctness: PASSED")
print("Maximum logit error:", max_error)
```

Our observed result:

``` text
Step 1: max error = 0.00000000
Step 2: max error = 0.00000572
Step 3: max error = 0.00000572
Step 4: max error = 0.00001526
Step 5: max error = 0.00000572

KV Cache correctness: PASSED
Maximum logit error: 1.52587890625e-05
```

Small floating-point differences can happen because different tensor
shapes and attention execution paths can produce slightly different
floating-point rounding.

The test confirms the cached path matches the full-context reference
within the chosen tolerance.

------------------------------------------------------------------------

# Part 9 --- Dynamic vs Static KV Cache

## 18. Dynamic KV Cache

Our current dynamic implementation uses:

``` python
k = torch.cat([past_k, k], dim=2)
v = torch.cat([past_v, v], dim=2)
```

Suppose the cache contains 8 positions and one new token arrives.

``` text
Old cache: [1, 4, 8, 32]
New K/V:   [1, 4, 1, 32]

torch.cat:
New cache: [1, 4, 9, 32]
```

`torch.cat()` creates new output tensors and copies the old and new data
into them.

On the next step, it creates even larger output tensors.

This is simple and convenient, but repeatedly allocating and copying can
add overhead.

## 19. Static / Preallocated KV Cache

A static cache allocates a fixed-capacity K and V buffer once.

For our model, if the capacity is 128:

``` text
K cache: [1, 4, 128, 32]
V cache: [1, 4, 128, 32]
```

When a new token arrives at position 8, write its K/V directly into
position 8.

Conceptually:

``` python
k_cache[:, :, 8:9, :].copy_(new_k)
v_cache[:, :, 8:9, :].copy_(new_v)
```

Then the attention operation reads only the valid prefix:

``` python
k_valid = k_cache[:, :, :9, :]
v_valid = v_cache[:, :, :9, :]
```

The unused capacity must not be included in attention.

### Dynamic vs static comparison

  -----------------------------------------------------------------------
  Feature                 Dynamic cache           Static cache
  ----------------------- ----------------------- -----------------------
  Allocation              Grows with              Allocated once
                          `torch.cat()`           

  Copy old K/V            Yes, on concatenation   No repeated old-cache
                                                  copy

  Capacity                Current sequence length Fixed maximum capacity

  Memory use              Grows as sequence grows Reserves full capacity

  Implementation          Simpler                 Requires position
                                                  tracking

  Potential benefit       Avoids recomputing old  Also reduces
                          K/V                     allocation/copy
                                                  overhead
  -----------------------------------------------------------------------

Static cache is not automatically faster in every workload. It reserves
more memory and still requires attention to read the valid cache prefix.

------------------------------------------------------------------------

## 20. Static cache attention code --- our next implementation

We have started adding static cache support to `models/attention.py`.

The current method accepts:

``` python
cache_position=None
static_cache=False
```

The static cache update concept is:

``` python
k_cache, v_cache = past_key_value

end_position = cache_position + S

k_cache[:, :, cache_position:end_position, :].copy_(k)
v_cache[:, :, cache_position:end_position, :].copy_(v)

k = k_cache[:, :, :end_position, :]
v = v_cache[:, :, :end_position, :]
```

Explanation:

-   `k_cache` and `v_cache` are the preallocated buffers.
-   `cache_position` is the first position where new tokens should be
    written.
-   `end_position` is the position just after the new tokens.
-   `.copy_()` writes into the existing buffer.
-   Attention sees only positions from zero through `end_position - 1`.

The current attention implementation also sets:

``` python
is_causal = (cache_position == 0)
```

This works for our intended flow:

-   Prefill: `cache_position=0`, and the complete prompt needs causal
    masking.
-   One-token decode: `cache_position > 0`, and all keys in the valid
    cache prefix are allowed.

**Important:** The attention change alone is not a complete static cache
implementation. The model and TransformerBlock must also pass the static
buffers and `cache_position` through every layer. We must then write a
dedicated correctness test before benchmarking.

Do not treat the static cache as complete until those steps pass.

------------------------------------------------------------------------

# Part 10 --- Performance and memory

## 21. Our measured benchmark

Our measured comparison:

``` text
Naive Generation:
Total time: 87.245 ms
Throughput: 366.78 tokens/sec

Dynamic KV Cached Generation:
Total time: 74.019 ms
Throughput: 432.32 tokens/sec

Speedup: 1.179x
Output identical: True
```

Speedup formula:

\[ Speedup = `\frac{T_{naive}}{T_{cached}}`{=tex} \]

\[ Speedup = `\frac{87.245}{74.019}`{=tex} `\approx 1.179`{=tex} \]

Latency reduction:

\[ Reduction = `\frac{87.245 - 74.019}{87.245}`{=tex} `\times 100`{=tex}
\]

\[ Reduction `\approx 15.16`{=tex}% \]

Throughput improvement:

\[ Improvement = `\frac{432.32 - 366.78}{366.78}`{=tex}
`\times 100`{=tex} \]

\[ Improvement `\approx 17.87`{=tex}% \]

This result is specific to our model, GPU, sequence lengths, batch size,
PyTorch version, and benchmark method.

## 22. How much memory does KV Cache use?

For a standard decoder-only model with equal K/V head dimensions,
approximate cache memory is:

\[ Memory = 2 `\times `{=tex}L `\times `{=tex}B `\times `{=tex}H
`\times `{=tex}S `\times `{=tex}D_h `\times `{=tex}bytes \]

Where:

-   `2` represents K and V.
-   `L` is number of Transformer layers.
-   `B` is batch size.
-   `H` is number of attention heads.
-   `S` is cached sequence length.
-   `D_h` is head dimension.
-   `bytes` is bytes per element (e.g. 4 for FP32, 2 for FP16).

For our model with 2 layers, batch size 1, 4 heads, sequence length 128,
head dimension 32, and FP32:

\[ 2 `\times 2`{=tex} `\times 1`{=tex} `\times 4`{=tex}
`\times 128`{=tex} `\times 32`{=tex} `\times 4`{=tex} \]

That equals 262,144 bytes, or 256 KiB.

This is only the K/V cache storage. It does not include model weights,
temporary tensors, activations, or allocator overhead.

For FP16, the same cache would use 128 KiB.

------------------------------------------------------------------------

# Part 11 --- Common misunderstandings

## 23. Does KV Cache store the model's entire hidden state?

No. In our implementation, the cache stores the Key and Value tensors
produced by each attention layer.

## 24. Does KV Cache eliminate all repeated computation?

No. It avoids recalculating K/V representations for previous tokens. The
new token still passes through every Transformer layer, and its query
still attends to the cached keys and values.

## 25. Does KV Cache make attention constant-time?

No. The new token must still attend to the existing context. As the
context grows, the attention operation for the new token has more keys
and values to read.

KV Cache reduces repeated processing of old tokens, but the decode
attention work still grows with context length.

## 26. Is KV Cache the same as quantization?

No.

-   KV Cache is a reuse strategy: store past K/V instead of recomputing
    them.
-   Quantization reduces the number of bits used to represent model
    weights or activations/cache values.

They solve different problems and can be combined.

## 27. Does static cache always outperform dynamic cache?

No. Static cache avoids repeated concatenation allocations and old-cache
copies, but it reserves a fixed capacity and still has memory access
costs. Benchmark it on the actual workload.

------------------------------------------------------------------------

# Part 12 --- Our learning and implementation checklist

### Concepts

-   [ ] Understand autoregressive generation.
-   [ ] Understand Q, K, and V.
-   [ ] Understand causal masking.
-   [ ] Understand why old K/V representations can be reused.
-   [ ] Understand prefill and decode.
-   [ ] Understand per-layer K/V cache shapes.
-   [ ] Understand dynamic vs static cache.

### Implementation

-   [x] Build a tiny decoder-only Transformer.
-   [x] Implement naive autoregressive generation.
-   [x] Add RoPE position offsets.
-   [x] Add dynamic K/V cache in attention.
-   [x] Propagate cache through TransformerBlock.
-   [x] Propagate cache through TinyTransformer.
-   [x] Implement cached generation.
-   [x] Compare cached logits with full-context logits.
-   [x] Benchmark naive vs dynamic cache.
-   [ ] Complete static cache propagation through all model layers.
-   [ ] Test static cache correctness.
-   [ ] Benchmark naive vs dynamic vs static cache.
-   [ ] Study cache memory scaling with sequence length and batch size.

------------------------------------------------------------------------

# Final mental model

If you remember only one thing, remember this:

**Without KV Cache:** Every time we generate a new token, we process the
old tokens again and recalculate their K/V representations.

**With KV Cache:** We calculate old K/V once, store them, and reuse
them. For each new token, we calculate only its new Q/K/V and attend to
the cached history.

**Dynamic cache:** Extends the cache using concatenation.

**Static cache:** Allocates storage once and writes new K/V into the
correct positions.

That is the core idea behind KV Cache in autoregressive Transformer
inference.
