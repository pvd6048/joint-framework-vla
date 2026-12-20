import unittest
from types import SimpleNamespace as Obj

import torch
from torch import nn

from joint.layers import disabled, forward, hooks, metrics, summarize


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn1 = nn.Identity()

    def forward(self, x):
        return self.attn1(x) + x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.action_head = Obj(
            action_horizon=50,
            action_decoder=nn.Identity(),
            vlln=nn.Identity(),
            model=Obj(transformer_blocks=[Block()]),
        )
        self.backbone = Obj(
            model=Obj(
                config=Obj(image_token_index=9),
                language_model=Obj(
                    model=Obj(layers=[nn.Identity() for _ in range(16)])
                ),
            )
        )

    def forward(self, inputs):
        h = inputs["input_ids"].float().unsqueeze(-1)
        for layer in self.backbone.model.language_model.model.layers:
            h = layer(h)
        self.action_head.vlln(h)
        x = torch.ones(2, 51, 7)
        x[:, 0] = 500
        x[:, 17:] = 1000
        self.action_head.action_decoder(self.action_head.model.transformer_blocks[0](x))
        mask = torch.zeros(2, 50, 7)
        mask[:, :16] = 1
        return {"action_mask": mask, "action_loss": mask}


class LayerTests(unittest.TestCase):
    def test_metrics(self):
        x = torch.randn(6, 3)
        scores = metrics(x, 2 * x)
        self.assertAlmostEqual(scores["cka_distance"], 0)
        self.assertAlmostEqual(scores["relative_shift"], 1)
        self.assertIsNone(metrics(x * 0, x)["cka_distance"])

    def test_restore(self):
        layer = Obj(scale=2.0)
        m = Model()
        with self.assertRaises(RuntimeError), disabled([layer]), hooks(m, 16):
            self.assertEqual(layer.scale, 0.0)
            raise RuntimeError
        self.assertEqual(layer.scale, 2.0)
        self.assertFalse(m.action_head.action_decoder._forward_hooks)

    def test_probe(self):
        m = Model()
        with hooks(m, 16) as values:
            z = forward(
                m,
                {
                    "input_ids": torch.tensor([[9, 1, 0], [9, 2, 0]]),
                    "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 0]]),
                },
                7,
                16,
                values,
            )
        self.assertEqual(z["vlm12.text"].tolist(), [[1.0], [2.0]])
        self.assertTrue((z["dit00.text"] == 2).all())
        self.assertTrue((z["velocity"] == 2).all())
        self.assertTrue((z["ratio.dit00.text"] == 1).all())
        z["swap"] = z["velocity"] + 1
        result = summarize([{k: [v] for k, v in z.items()}] * 2)
        self.assertEqual(result["scores"]["lora_swap_rms"], 1.0)
