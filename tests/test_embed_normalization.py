import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from bioclip.__main__ import parse_args
from bioclip.commands import embed, run
from bioclip.predict import BaseClassifier


class TestEmbedNormalization(unittest.TestCase):
    def setUp(self):
        self.features = {
            'leaf.jpg': torch.tensor([3.0, 4.0]),
            'zero.jpg': torch.tensor([0.0, 0.0]),
            'tree.jpg': torch.tensor([0.0, -2.0]),
        }
        self.classifier = SimpleNamespace(
            model_str='test-model',
            device='cpu',
            preprocess=lambda image: image,
            model=SimpleNamespace(encode_image=lambda batch: batch),
            ensure_rgb_image=lambda path: self.features[path],
        )
        # Exercise the real feature method and its normalization, without loading model weights.
        self.classifier.create_image_features = BaseClassifier.create_image_features.__get__(
            self.classifier
        )

    def cli_output(self, flags, batch_size=2):
        args = parse_args(['embed', *self.features, '--batch-size', str(batch_size), *flags])
        with patch('bioclip.commands.BaseClassifier', return_value=self.classifier) as constructor:
            with patch('sys.stdout', new_callable=io.StringIO) as stdout:
                run(args)
        constructor.assert_called_once_with(device='cpu', model_str=None, pretrained_str=None)
        return stdout.getvalue()

    def test_default_and_explicit_raw_outputs_are_identical(self):
        default = self.cli_output([])
        explicit_raw = self.cli_output(['--no-normalize'])
        self.assertEqual(default, explicit_raw)
        self.assertEqual(json.loads(default), {
            'model': 'test-model',
            'embeddings': {'leaf.jpg': [3.0, 4.0], 'zero.jpg': [0.0, 0.0],
                           'tree.jpg': [0.0, -2.0]},
        })

    def test_normalized_output_values_and_zero_vector(self):
        result = json.loads(self.cli_output(['--normalize']))
        self.assertEqual(set(result), {'model', 'embeddings'})
        self.assertEqual(list(result['embeddings']), list(self.features))
        vectors = torch.tensor(list(result['embeddings'].values()))
        torch.testing.assert_close(vectors, torch.tensor([[0.6, 0.8], [0.0, 0.0], [0.0, -1.0]]))
        self.assertTrue(torch.isfinite(vectors).all())
        torch.testing.assert_close(torch.linalg.vector_norm(vectors, dim=1),
                                   torch.tensor([1.0, 0.0, 1.0]))

    def test_normalized_results_do_not_depend_on_batch_size(self):
        results = [json.loads(self.cli_output(['--normalize'], batch_size=size))
                   for size in (1, 2, 10)]
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])

    def test_normalized_file_output_matches_stdout(self):
        expected = json.loads(self.cli_output(['--normalize']))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'embeddings.json'
            args = parse_args(['embed', *self.features, '--normalize', '--output', str(output)])
            with patch('bioclip.commands.BaseClassifier', return_value=self.classifier):
                run(args)
            self.assertEqual(json.loads(output.read_text()), expected)

    def test_direct_embed_defaults_to_raw_and_accepts_normalization(self):
        outputs = []
        for options in ({}, {'normalize': False}, {'normalize': True}):
            with patch('bioclip.commands.BaseClassifier', return_value=self.classifier):
                with patch('sys.stdout', new_callable=io.StringIO) as stdout:
                    embed(['leaf.jpg'], 'stdout', **options)
            outputs.append(json.loads(stdout.getvalue())['embeddings']['leaf.jpg'])
        self.assertEqual(outputs[0], [3.0, 4.0])
        self.assertEqual(outputs[0], outputs[1])
        torch.testing.assert_close(torch.tensor(outputs[2]), torch.tensor([0.6, 0.8]))
