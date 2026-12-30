"""A two-branch decoder binds the same logical graph to different layouts."""

import unittest

from costmodel.planning.modality import _blocks, _packed_mask, gradient_buckets, plan_modalities
from costmodel.prediction import CostModel


def sample():
    config = dict(
        llm_config=dict(
            hidden_size=128,
            intermediate_size=384,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=16,
            vocab_size=512,
            num_hidden_layers=2,
            attention_bias=False,
            hidden_act="silu",
        ),
        vision_config=dict(llm_hidden_size=128, hidden_size=32, num_channels=3, patch_size=4),
        downsample_ratio=0.5,
        fm_head_layers=2,
        fm_head_mlp_ratio=1,
        use_pixel_head=False,
        use_adaLN=False,
        add_noise_scale_embedding=True,
        extra_num_layers_post=0,
        tie_word_embeddings=False,
    )
    return dict(
        model=dict(schema="ModalityDecoder.v1", config=config),
        hardware=dict(gpu="H800"),
        training=dict(
            world_size=4,
            tp=2,
            gtp=1,
            recompute_layers=1,
            global_batch_size=2,
            micro_batch_size=1,
            overlap_grad_reduce=True,
        ),
        batches=[
            [
                dict(tokens=128, generation=0, vision=64, images=0, documents=[32, 96]),
                dict(tokens=96, generation=79, vision=0, images=2, effective_tokens=91),
            ]
        ],
    )


class ModalityTest(unittest.TestCase):
    def test_gradient_partials_scale_with_rows_and_parallel_columns(self):
        from costmodel.hardware.performance import stages, theoretical_step
        from costmodel.planning.elementwise import narrow_rms_norm

        hw = dict(gpu="H800", implementations={"rmsnorm.bf16.finalize.4x32": dict(cta_GBps=5)})
        for rows, width, partials, blocks in ((17, 32, 5, 1), (800, 64, 128, 2), (801, 96, 128, 3)):
            main, reduction = narrow_rms_norm(rows, width, 128, backward=True)
            self.assertEqual(main["workspace"], 4 * partials * width)
            self.assertEqual(reduction["bytes"], main["workspace"] + 2 * width)
            self.assertEqual(reduction["parallel_ctas"], blocks)
            first, last = stages(0, (main, reduction), dict(world_size=1, pp=1), hw)
            self.assertEqual(last["discrete"]["sm"], blocks)
            self.assertEqual(last["effective"]["g0.hbm"], blocks * 5)
            self.assertEqual(theoretical_step(last)[1] * blocks * 5, reduction["bytes"])
            self.assertGreater(first["effective"]["g0.hbm"], blocks * 5)

    def test_separate_spatial_norm_and_eager_rotation(self):
        raw = sample()
        training = dict(
            raw["training"],
            spatial_transform=dict(implementation="eager_three_axis", max_gradient_ctas=300),
        )
        graph = CostModel().trace(raw["model"])
        plan = plan_modalities(graph, training, raw["hardware"], raw["batches"])
        operations = [
            op
            for row, (label, _, op) in zip(plan.rows, plan.labels)
            if row[0] == 2 and label[:3] == (0, 0, "backward")
        ]
        gradients = [op for op in operations if op["name"] == "RMSNorm.finalize"]
        self.assertEqual(len(gradients), 8)
        self.assertEqual(
            sum(op["flops"] for op in operations if op["name"] == "RoPE"), 96 * (4 + 2) * 16 * 7 // 2
        )
        result = plan.execute()
        self.assertEqual(result["starts"], result["finishes"])

    def test_one_trace_different_groups(self):
        raw = sample()
        analyzer = CostModel()
        graph = analyzer.trace(raw["model"])
        self.assertFalse(any(n.op in ("ColumnLinear", "RowLinear") for n in graph.calls))
        self.assertEqual(sum(n.op == "JointAttention" for n in graph.calls), 2)
        self.assertEqual(
            graph.parameters["language_model.model.layers.1.self_attn.v_proj.weight"].shape, (64, 128)
        )
        self.assertEqual(len(graph.parameters), 26 * 2 + 24)
        first = analyzer.predict_modalities(raw)
        self.assertEqual(first["tokens"], 219)
        self.assertEqual(first["starts"], first["finishes"])
        self.assertGreater(first["cache"]["hits"], first["cache"]["misses"])
        self.assertNotEqual(first["consumed"]["g0.bf16"], first["consumed"]["g2.bf16"])
        raw["training"]["gtp"] = 2
        second = analyzer.predict_modalities(raw)
        self.assertEqual(second["structure"], graph.fingerprint)
        self.assertEqual(first["structure"], second["structure"])
        self.assertEqual(first["consumed"]["g2.bf16"], second["consumed"]["g2.bf16"])
        # Sharding reduces the weights but also shrinks the optimizer
        # group for unsharded parameters. Verify actual storage instead
        # of assuming the ordering of peaks for a small visual stem.
        plan = plan_modalities(graph, raw["training"], raw["hardware"], raw["batches"])
        for rank in range(4):
            static = [n for r, n, start, _ in plan.storage if r == rank and start is None]
            self.assertEqual(len(static), 1)
            optimizer = next(
                op
                for row, (_, _, op) in zip(plan.rows, plan.labels)
                if row[0] == rank and op["name"] == "AdamW"
            )
            self.assertEqual(static[0], 18 * (optimizer["flops"] // 15))
            self.assertLess(static[0], second["peaks"][rank])

    def test_sparse_attention_padded_gradient_reduction_and_layout(self):
        from costmodel.planning.modality import _extents, _joint_attention

        graph = CostModel().trace(sample()["model"])
        node = next(n for n in graph.calls if n.op == "JointAttention")
        segments = [(21, 15, 4), (30, 20, 5)]
        sizes = _extents(dict(tokens=95, images=2, generation=35, vision=0, segments=segments), 32)
        forward = list(_joint_attention(node, sizes, 2, False))
        back = list(_joint_attention(node, sizes, 2, True))
        self.assertEqual(sum(x["flops"] for x in forward), 4 * sizes["issued_pairs"] * 4 * 16)
        self.assertEqual(
            sum(x["flops"] for x in back if x["dtype"] == "bf16"), 14 * sizes["issued_pairs"] * 4 * 16
        )
        by_pass = {op["pass_name"]: op for op in back}
        self.assertEqual(by_pass["zero_dout"]["bytes"], 2 * 96 * 4 * 16)
        self.assertEqual(by_pass["delta"]["workspace"], 4 * 96 * 4)
        self.assertEqual(by_pass["dkdv"]["workspace"], 8 * 96 * 4 * 16)
        self.assertEqual(by_pass["reduce"]["bytes"], (8 * 4 + 4 * 2) * 96 * 16)
        self.assertEqual(by_pass["reduce"]["flops"], 2 * (4 - 2) * 96 * 16)
        self.assertEqual(by_pass["dq"]["sfu_ops"], 4 * sizes["issued_pairs"])
        self.assertEqual(sum(op.get("useful", 0) for op in back), 8 * sizes["pairs"] * 4 * 16)

    def test_parameter_prefetch_uses_the_same_buckets_and_waits_before_first_use(self):
        raw = sample()
        graph = CostModel().trace(raw["model"])
        training = dict(raw["training"], gradient_bucket_elements=25000)

        def build(overlap):
            return plan_modalities(
                graph, dict(training, overlap_param_gather=overlap), raw["hardware"], raw["batches"]
            )

        first, second = build(False), build(True)

        def transfers(plan):
            return sorted(
                (row[0], op["bytes"])
                for row, (label, _, op) in zip(plan.rows, plan.labels)
                if label != "join" and label[2] == "update"
            )

        self.assertEqual(transfers(first), transfers(second))
        self.assertTrue(transfers(first))
        waits = set()
        for i, (label, stream, op) in enumerate(second.labels):
            if label == "join":
                waits.update(second.rows[i][3])
        for i, (label, stream, op) in enumerate(second.labels):
            if stream == "weights":
                self.assertIn(i, waits)
        self.assertEqual(first.execute()["consumed"], second.execute()["consumed"])

    def test_mask_covers_multiple_images_without_cross_document_edges(self):
        segments = [(2, 5, 1), (4, 1, 3), (3, 0, 0)]
        # Exhaustively enumerate the two packed regions in token order.
        docs = [
            (doc, pos, left <= pos < left + img)
            for doc, (left, img, right) in enumerate(segments)
            for pos in range(left + img + right)
        ]
        packed = sorted(docs, key=lambda t: not t[2])
        visible = [
            (q, k)
            for q, (i, p, gen) in enumerate(packed)
            for k, (j, t, img) in enumerate(packed)
            if i == j and (gen and img or not img and t <= p)
        ]
        for tile in (1, 2, 4, 8, 16, 32):
            blocks = {(q // tile, k // tile) for q, k in visible}
            self.assertEqual(_packed_mask(segments, tile), (len(visible), len(blocks) * tile * tile))

    def test_shared_registration_buffer_and_packed_linears(self):
        raw = sample()
        config = dict(raw["training"], gtp=2, overlap_grad_reduce=False)
        graph = CostModel().trace(raw["model"])
        buckets = gradient_buckets(graph, _blocks(graph), 2, 2, 2, config)
        self.assertEqual(len(buckets), 1)
        self.assertTrue(buckets[0][2])
        plan = plan_modalities(graph, config, raw["hardware"], raw["batches"])
        commands = [(key, op) for row, (key, _, op) in zip(plan.rows, plan.labels) if row[0] == 2]
        linears = [
            (key, op) for key, op in commands if key[:3] == (0, 0, "forward") and op["name"] == "Linear"
        ]
        self.assertEqual(len(linears), 8)
        self.assertEqual(
            [op["matrix_shape"] for key, op in linears if len(key) == 6], [(79, 128, 128), (17, 128, 128)]
        )
        logits = next(
            op
            for key, op in commands
            if key[:3] == (0, "loss", "forward") and op.get("matrix_shape", ())[1:] == (256, 128)
        )
        self.assertEqual(logits["matrix_shape"], (96, 256, 128))
        self.assertFalse(any(key[2] in ("gradient", "update") for key, _ in commands))
        self.assertEqual(sum(key[2] == "finalize" for key, _ in commands), 2)

    def test_replay_and_work_conservation(self):
        raw = sample()
        graph = CostModel().trace(raw["model"])

        def run(tp, checkpoint):
            cfg = dict(raw["training"], world_size=2 * tp, tp=tp, recompute_layers=checkpoint)
            plan = plan_modalities(graph, cfg, raw["hardware"], raw["batches"])
            # Patch embeddings, conditioning and the image loss head
            # are replicated. Only decoder projections are TP sharded.
            counts = sum(
                op["flops"] for label, _, op in plan.labels if op.get("gemm") and label[1] in (0, 1)
            )
            return counts, plan.execute()

        baseline, serial = run(1, 0)
        split, parallel = run(2, 0)
        replay, checkpoint = run(2, 2)
        self.assertEqual(baseline, split)
        self.assertGreater(replay, split)
        self.assertGreater(serial["consumed"]["g0.bf16"], parallel["consumed"]["g0.bf16"])
        self.assertLess(max(checkpoint["peaks"]), max(parallel["peaks"]))

    def test_mismatched_batches_are_rejected(self):
        raw = sample()
        raw["training"]["global_batch_size"] = 3
        with self.assertRaises(ValueError):
            CostModel().predict_modalities(raw)
