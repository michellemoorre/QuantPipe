from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from experiments.ple_sparse_coding.clean_aqlm_codec import (
    CleanAQLMPLEEmbedding,
    assign_aqlm,
    build_clean_aqlm_ple_from_weight,
    load_clean_aqlm_payload,
    optimize_aqlm_codebooks,
    pack_uint_indices,
    reconstruction_error_report,
    reconstruction_mse,
    save_clean_aqlm_payload,
    unpack_uint_indices,
)
from pipeline.steps.ple_aqlm_coding import _build_row_weights, _config_bool


class CleanAQLMCodecTest(unittest.TestCase):
    def test_uint_index_bitpack_roundtrip(self) -> None:
        shape = (2, 3, 17, 2)
        count = math.prod(shape)
        for bit_width in (1, 2, 4, 5, 7, 8, 10, 16):
            with self.subTest(bit_width=bit_width):
                values = (torch.arange(count, dtype=torch.long) % (1 << bit_width)).reshape(shape)
                packed = pack_uint_indices(values, bit_width, chunk_values=16)
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertEqual(packed.numel(), math.ceil(count * bit_width / 8))
                restored = unpack_uint_indices(packed, shape, bit_width, dtype=torch.long, chunk_values=16)
                self.assertTrue(torch.equal(restored, values))

    def test_clean_aqlm_forward_matches_manual_reconstruction(self) -> None:
        codes = torch.tensor(
            [
                [
                    [[0, 1], [1, 2], [2, 3], [3, 0], [1, 1]],
                    [[1, 0], [2, 1], [3, 2], [0, 3], [2, 2]],
                ],
                [
                    [[2, 0], [3, 1], [0, 2], [1, 3], [3, 3]],
                    [[3, 2], [0, 3], [1, 0], [2, 1], [0, 0]],
                ],
            ],
            dtype=torch.long,
        )
        codebooks = torch.arange(2 * 2 * 2 * 4 * 3, dtype=torch.float32).reshape(2, 2, 2, 4, 3) / 10.0
        module = CleanAQLMPLEEmbedding(
            codes=codes,
            codebooks=codebooks,
            ple_dim=6,
            embed_scale=2.0,
            compute_dtype=torch.float32,
            index_storage_bits=2,
        )
        input_ids = torch.tensor([[0, 3, 4], [2, 1, 0]], dtype=torch.long)
        actual = module(input_ids).reshape(2, 3, 2, 6) / 2.0

        expected = torch.empty(2, 3, 2, 6)
        for b in range(input_ids.shape[0]):
            for s in range(input_ids.shape[1]):
                token = int(input_ids[b, s])
                for layer in range(2):
                    for group in range(2):
                        col0 = group * 3
                        expected[b, s, layer, col0 : col0 + 3] = (
                            codebooks[layer, group, 0, codes[layer, group, token, 0]]
                            + codebooks[layer, group, 1, codes[layer, group, token, 1]]
                        )
        self.assertTrue(torch.allclose(actual, expected))

    def test_dense_materialization_matches_clean_aqlm_forward(self) -> None:
        codes = (torch.arange(2 * 2 * 7 * 1, dtype=torch.long) % 4).reshape(2, 2, 7, 1)
        codebooks = torch.randn(2, 2, 1, 4, 3)
        module = CleanAQLMPLEEmbedding(
            codes=codes,
            codebooks=codebooks,
            ple_dim=6,
            embed_scale=2.0,
            compute_dtype=torch.float32,
            index_storage_bits=2,
        )
        dense = module.to_dense_embedding(dtype=torch.float32, device=torch.device("cpu"), token_chunk=3)
        input_ids = torch.tensor([[0, 6, 2], [4, 1, 3]], dtype=torch.long)
        self.assertTrue(torch.allclose(dense(input_ids), module(input_ids)))

    def test_clean_aqlm_payload_is_packed_and_roundtrips(self) -> None:
        codes = (torch.arange(2 * 2 * 11 * 2, dtype=torch.long) % 32).reshape(2, 2, 11, 2)
        codebooks = torch.randn(2, 2, 2, 32, 3)
        module = CleanAQLMPLEEmbedding(
            codes=codes,
            codebooks=codebooks,
            ple_dim=6,
            embed_scale=1.5,
            compute_dtype=torch.float32,
            index_storage_bits=5,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "clean_aqlm_ple.pt"
            save_clean_aqlm_payload(path, module)
            payload = torch.load(path, map_location="cpu", weights_only=False)

            self.assertEqual(payload["format"], "clean_aqlm_ple_v2")
            self.assertNotIn("codes", payload)
            self.assertEqual(payload["codes_packed"].numel(), math.ceil(codes.numel() * 5 / 8))

            loaded = load_clean_aqlm_payload(path, compute_dtype=torch.float32)
        input_ids = torch.tensor([[0, 4, 10, 3]], dtype=torch.long)
        self.assertTrue(torch.equal(loaded.codes, module.codes))
        self.assertTrue(torch.allclose(loaded(input_ids), module(input_ids)))
        self.assertEqual(loaded.storage_bytes()["total"], payload["storage_bytes"]["total"])

    def test_aqlm_refit_does_not_increase_weighted_training_mse(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(24, 3)
        codebooks = [x[torch.tensor([0, 5, 10, 15])].clone()]
        weights = torch.linspace(0.5, 2.0, x.shape[0])
        _, recon_before = assign_aqlm(x, codebooks, assignment="greedy", beam_size=1, chunk=8)
        before = reconstruction_mse(x, recon_before, weights)

        optimized, stats = optimize_aqlm_codebooks(
            x,
            codebooks,
            iters=2,
            assignment="greedy",
            beam_size=1,
            assign_chunk=8,
            sample_weight=weights,
            verbose=False,
        )
        _, recon_after = assign_aqlm(x, optimized, assignment="greedy", beam_size=1, chunk=8)
        after = reconstruction_mse(x, recon_after, weights)

        self.assertLessEqual(after, before + 1.0e-6)
        self.assertEqual(len(stats), 2)
        self.assertLessEqual(stats[-1]["train_mse_after"], stats[0]["train_mse_before"] + 1.0e-6)

    def test_objective_weighted_build_reports_weighted_reconstruction(self) -> None:
        torch.manual_seed(1)
        weight = torch.tensor(
            [
                [1.0, 0.0, 0.0, 1.0],
                [0.9, 0.1, 0.1, 0.9],
                [-1.0, 0.0, 0.0, -1.0],
                [-0.9, -0.1, -0.1, -0.9],
                [0.0, 1.0, 1.0, 0.0],
                [0.1, 0.9, 0.9, 0.1],
            ],
            dtype=torch.float32,
        )
        objective_weights = torch.tensor([[[4.0, 1.0], [1.0, 4.0]]], dtype=torch.float32)
        module = build_clean_aqlm_ple_from_weight(
            weight,
            num_layers=1,
            ple_dim=4,
            group_size=2,
            num_codes=2,
            stages=1,
            kmeans_iters=2,
            kmeans_chunk=4,
            assign_chunk=4,
            assignment="greedy",
            beam_size=1,
            train_tokens=None,
            device=torch.device("cpu"),
            output_dtype=torch.float32,
            seed=7,
            verbose=False,
            objective_weights=objective_weights,
        )
        report = reconstruction_error_report(
            original_weight_2d=weight,
            compressed=module,
            num_layers=1,
            ple_dim=4,
            num_sample_tokens=6,
            seed=11,
            objective_weights=objective_weights,
        )
        self.assertIn("objective_weighted_rel_mse", report)
        self.assertTrue(torch.isfinite(module.codebooks).all())
        self.assertGreaterEqual(report["objective_weighted_rel_mse"], 0.0)

    def test_row_weights_from_jsonl_input_ids(self) -> None:
        class FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [ord(ch) % 10 for ch in text]

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "view.jsonl"
            rows = [
                {"input_ids": [1, 2, 2, 99]},
                {"text": "ab"},
            ]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

            weights, stats, train_token_ids = _build_row_weights(
                mode="calibration_view",
                vocab_size=10,
                tokenizer=FakeTokenizer(),
                processor=None,
                view_file=path,
                text_file=None,
                text_key="text",
                input_ids_key="input_ids",
                max_records=2,
                text_add_special_tokens=False,
                smoothing=0.0,
                power=1.0,
                clip=10.0,
                torch=torch,
            )

        self.assertIsNotNone(stats)
        self.assertEqual(stats["records"], 2)
        self.assertEqual(stats["in_vocab_tokens"], 5)
        self.assertEqual(sorted(train_token_ids.tolist()), [1, 2, 7, 8])
        self.assertAlmostEqual(float(weights.mean().item()), 1.0, places=5)

    def test_config_bool_parses_strings(self) -> None:
        cases = [
            (True, True),
            (False, False),
            ("true", True),
            ("false", False),
            ("0", False),
            ("1", True),
            ("off", False),
            ("on", True),
        ]
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertIs(_config_bool({"flag": value}, "flag", True), expected)

    def test_config_bool_rejects_ambiguous_string(self) -> None:
        with self.assertRaises(ValueError):
            _config_bool({"flag": "definitely"}, "flag", True)


if __name__ == "__main__":
    unittest.main()
