"""Regression tests for the raw CLIP branch in HASTEN's evaluation ensemble."""
import unittest
from types import SimpleNamespace

import numpy as np
import open_clip
import torch
from torch import nn

from convs.linears import CosineLinear
from models.hasten import Learner
from utils.inc_net import hyper_net


def make_learner():
    torch.manual_seed(1993)
    # Use the actual OpenCLIP embedding/projection, without pretrained weights.
    model = open_clip.CLIP(
        embed_dim=16,
        vision_cfg=dict(layers=1, width=64, head_width=16, patch_size=8, image_size=32),
        text_cfg=dict(layers=1, width=32, heads=2, context_length=8, vocab_size=128),
    )
    # Build the same two feature branches without downloading ViT-B-16.
    net = hyper_net.__new__(hyper_net)
    nn.Module.__init__(net)
    net.model = model
    net.visual = model.visual
    net.visual_proj = net.visual.proj
    net.Image_Adapter = nn.ModuleList([nn.Linear(16, 16)])
    net.Text_Adapter = nn.ModuleList([nn.Linear(16, 16)])
    net.learned_lorentz_exp = nn.Linear(16, 16)
    net.fc = CosineLinear(16, 6)
    net.curv = torch.tensor(1.0)

    def tokenizer(texts):
        ids = torch.tensor([[1, 2 + int(text[-1]), 127, 0, 0, 0, 0, 0] for text in texts])
        return SimpleNamespace(cuda=lambda: ids)  # The learner tokenizes on CUDA by default.

    net.tokenizer = tokenizer
    learner = Learner.__new__(Learner)
    learner._device = torch.device("cpu")
    learner._network = net.eval()
    learner.args = {"tuned_epoch": 3, "stat": 0.85}
    learner._total_classes = 6
    learner.topk = 5
    learner.data_manager = SimpleNamespace(
        _class_to_label=[str(i) for i in range(6)], _data_to_prompt=["a {}", "the {}"]
    )
    return learner


class EvaluationReuseTest(unittest.TestCase):
    def setUp(self):
        self.learner = make_learner()
        self.net = self.learner._network
        self.batches = [(None, torch.randn(n, 3, 32, 32), torch.arange(n)) for n in (2, 1)]
        with torch.no_grad():
            expected = [self.net.model.encode_image(x) for _, x, _ in self.batches]
        self.expected = [x / x.norm(dim=-1, keepdim=True) for x in expected]
        self.visual_calls = []
        self.raw_inputs = []
        self.net.visual.transformer.register_forward_hook(lambda *args: self.visual_calls.append(None))
        self.net.fc.register_forward_pre_hook(lambda _, args: self.raw_inputs.append(args[0].clone()))

    def check_raw_branch(self):
        self.assertEqual(len(self.raw_inputs), len(self.expected))
        for actual, expected in zip(self.raw_inputs, self.expected):
            torch.testing.assert_close(actual, expected)
        self.assertEqual(len(self.visual_calls), len(self.batches))

    def test_end_of_task_rankings(self):
        predictions, targets = self.learner._eval_cnn(self.batches)
        self.assertEqual(predictions[0].shape, (3, 5))
        np.testing.assert_equal(targets, [0, 1, 0])
        self.check_raw_branch()

    def test_final_epoch_accuracy(self):
        self.learner._compute_accuracy(self.net, self.batches, epoch=2)
        self.check_raw_branch()

    def test_intermediate_epoch_skips_raw_classifier(self):
        self.learner._compute_accuracy(self.net, self.batches, epoch=0)
        self.assertEqual(self.raw_inputs, [])
        self.assertEqual(len(self.visual_calls), len(self.batches))


if __name__ == "__main__":
    unittest.main()
