# Where a call line that fills ONE parameter runs past the hover's width (~80-88 characters
# on your screen). Wrapping only like the def (more than one parameter) leaves these on one line,
# and the hover box breaks them, often inside a shape. Hover the marked names.
import torch
from torch import Tensor, nn


# 1. softmax(-1): one parameter, but the shape is long and printed twice.
def probs(logits: Tensor):
    # logits: [n_layer, batch_size, block_size, vocab_size]
    return logits.softmax(-1)  # hover softmax


# 2. expand(...): everything goes to *size, one parameter.
def tops(top: Tensor, n_layer: int):
    # top: long[batch_size, block_size, 1]
    return top.expand(n_layer, -1, -1, -1)  # hover expand


# 3. torch.cat([...]): one parameter, a list of three shaped tensors.
def layers(embed: Tensor, attn: Tensor, ffn: Tensor):
    # embed: [1, B, T, E]
    # attn: [L, B, T, E]
    # ffn: [L, B, T, E]
    return torch.cat([embed, attn, ffn])  # hover cat


# 4. A module call: one parameter.
class GPT(nn.Module):
    def forward(self, idx: Tensor) -> Tensor:
        # idx: long[batch_size, block_size]
        # out: [batch_size, block_size, vocab_size]
        ...


def run(model: GPT, idx: Tensor):
    # idx: long[batch_size, block_size]
    return model(idx)  # hover model


# The same calls with one-letter dims stay short, under 80 either way:
def short(logits: Tensor, top: Tensor, L: int):
    # logits: [L, B, T, V]
    # top: long[B, T, 1]
    logits.softmax(-1)  # (call) Tensor[L, B, T, V].softmax(-1) -> Tensor[L, B, T, V]
    top.expand(L, -1, -1, -1)  # (call) Tensor long[B, T, 1].expand(L, -1, -1, -1) -> Tensor long[L, B, T, 1]


reveal_type(probs)
reveal_type(tops)
reveal_type(layers)
reveal_type(run)
