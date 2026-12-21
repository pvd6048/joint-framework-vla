"""Collect token-aligned DiT outputs within exactly one flow step."""

import torch
import torch.nn.functional as F

BLOCKS = (12, 26, 28, 31)


class Fusion:
    def __init__(self, model, blocks=BLOCKS, raw_decoder=False):
        self.raw_decoder = raw_decoder
        self.blocks = tuple(blocks)
        if self.blocks != BLOCKS:
            raise ValueError("Unexpected fusion layout")
        self.values = {}
        self.handles = []
        modules = model.action_head.model.transformer_blocks
        if len(modules) != 32:
            raise ValueError("Expected 32 DiT blocks")
        for i in self.blocks:
            self.handles.append(modules[i].register_forward_hook(self.record(i)))

    def record(self, i):
        def hook(module, args, out):
            if i in self.values:
                raise RuntimeError("Stale DiT capture")
            self.values[i] = out.detach()

        return hook

    def take(self, decoder, real):
        values, self.values = self.values, {}
        if tuple(values) != self.blocks:
            raise RuntimeError("Incomplete DiT capture")
        pieces = []
        for x in [*values.values(), decoder]:
            if x.shape[:2] != decoder.shape[:2]:
                raise ValueError("DiT and decoder tokens differ")
            y = x[:, real].float()
            pieces.append(F.layer_norm(y, (y.size(-1),)).to(decoder.dtype))
        if self.raw_decoder:
            pieces[-1] = decoder[:, real]
        return torch.cat(pieces, dim=-1)

    def close(self):
        for h in self.handles:
            h.remove()
        self.values.clear()
