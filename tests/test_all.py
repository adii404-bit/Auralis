from __future__ import annotations

import importlib.util
import json
import struct
import tempfile
import unittest
from pathlib import Path

from local_agent.agent.parser import parse_model_output
from local_agent.agent.prompt import Message, format_chatml
from local_agent.engine.backend import detect_backend, get_device_telemetry
from local_agent.engine.config import ModelConfig
from local_agent.engine.tokenizer import BPETokenizer, bytes_to_unicode
from local_agent.engine.types import GenerationStats, SamplerConfig
from local_agent.engine.weights import inspect_safetensors_header
from local_agent.rag import LocalRAGIndex
from local_agent.tools import (
    ToolRegistry,
    register_filesystem_tools,
    register_python_tool,
    register_rag_tools,
    register_shell_tool,
)

HAS_MLX = importlib.util.find_spec("mlx") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None

if HAS_MLX:
    import mlx.core as mx
    from local_agent.engine.model import Transformer
    from local_agent.engine.sampler import generate_stream


def _make_tiny_transformer_weights(
    cfg: ModelConfig,
    quantize: bool = False,
) -> dict[str, mx.array]:
    mx.random.seed(42)
    h = cfg.hidden_size
    inter = cfg.intermediate_size
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    hd = cfg.head_dim
    v = cfg.vocab_size

    def rand_w(out_dim: int, in_dim: int) -> mx.array:
        return (mx.random.normal((out_dim, in_dim)) * 0.05).astype(mx.float32)

    weights: dict[str, mx.array] = {}

    def put_linear(prefix: str, out_dim: int, in_dim: int, with_bias: bool = False) -> None:
        w = rand_w(out_dim, in_dim)
        if quantize:
            wq, scales, biases = mx.quantize(w, group_size=cfg.quant_group_size or 32, bits=cfg.quant_bits or 4)
            weights[f"{prefix}.weight"] = wq
            weights[f"{prefix}.scales"] = scales
            weights[f"{prefix}.biases"] = biases
        else:
            weights[f"{prefix}.weight"] = w
        if with_bias:
            weights[f"{prefix}.bias"] = mx.zeros((out_dim,), dtype=mx.float32)

    put_linear("model.embed_tokens", v, h)
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        weights[f"{p}.input_layernorm.weight"] = mx.ones((h,), dtype=mx.float32)
        weights[f"{p}.post_attention_layernorm.weight"] = mx.ones((h,), dtype=mx.float32)
        put_linear(f"{p}.self_attn.q_proj", n_heads * hd, h, with_bias=True)
        put_linear(f"{p}.self_attn.k_proj", n_kv * hd, h, with_bias=True)
        put_linear(f"{p}.self_attn.v_proj", n_kv * hd, h, with_bias=True)
        put_linear(f"{p}.self_attn.o_proj", h, n_heads * hd, with_bias=False)
        put_linear(f"{p}.mlp.gate_proj", inter, h)
        put_linear(f"{p}.mlp.up_proj", inter, h)
        put_linear(f"{p}.mlp.down_proj", h, inter)

    weights["model.norm.weight"] = mx.ones((h,), dtype=mx.float32)
    if not cfg.tie_word_embeddings:
        put_linear("lm_head", v, h)

    mx.eval(*weights.values())
    return weights


class TestBPETokenizer(unittest.TestCase):
    def _build_toy_tokenizer(self) -> BPETokenizer:
        b2u = bytes_to_unicode()
        vocab = {ch: i for i, ch in enumerate(b2u.values())}
        merges = [
            ("h", "e"),
            ("he", "l"),
            ("hel", "l"),
            ("hell", "o"),
            (b2u[ord(" ")], "w"),
            (b2u[ord(" ")] + "w", "o"),
        ]
        next_id = len(vocab)
        for a, b in merges:
            vocab[a + b] = next_id
            next_id += 1

        special = {"<|im_start|>": next_id, "<|im_end|>": next_id + 1}
        added = {"<tool_call>": next_id + 2, "</tool_call>": next_id + 3}
        return BPETokenizer(vocab=vocab, merges=merges, special_tokens=special, added_tokens=added)

    def test_encode_decode_roundtrip_with_unicode_and_special(self) -> None:
        tok = self._build_toy_tokenizer()
        text = "<|im_start|>user\n<tool_call>hello world 🚀 — café!</tool_call><|im_end|>"
        ids = tok.encode(text, allow_special=True)
        self.assertEqual(ids[0], tok.token_to_id("<|im_start|>"))
        self.assertEqual(ids[-1], tok.token_to_id("<|im_end|>"))
        self.assertIn(tok.token_to_id("<tool_call>"), ids)
        self.assertIn(tok.token_to_id("</tool_call>"), ids)
        self.assertEqual(tok.decode(ids, skip_special_tokens=False), text)
        self.assertEqual(
            tok.decode(ids, skip_special_tokens=True),
            "user\n<tool_call>hello world 🚀 — café!</tool_call>",
        )

    def test_stream_decoder_handles_split_multibyte_emoji(self) -> None:
        tok = self._build_toy_tokenizer()
        text = "hi 🚀🔥 café"
        ids = tok.encode(text, allow_special=False)
        sd = tok.create_stream_decoder()
        out = "".join(sd.push(tid) for tid in ids) + sd.flush()
        self.assertEqual(out, text)
        self.assertNotIn("\ufffd", out)


@unittest.skipUnless(HAS_MLX, "MLX backend not installed on this platform")
class TestTransformerEngine(unittest.TestCase):
    def test_kv_cache_matches_full_forward_and_fused_matches_naive(self) -> None:
        cfg = ModelConfig(
            model_type="qwen2",
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=512,
            tie_word_embeddings=False,
            eos_token_ids=(1,),
        )
        weights = _make_tiny_transformer_weights(cfg, quantize=False)
        model_fused = Transformer(cfg, weights, use_fused_sdpa=True)
        model_naive = Transformer(cfg, weights, use_fused_sdpa=False)

        prompt = [5, 12, 33, 7, 42, 19]
        ids = mx.array([prompt], dtype=mx.int32)

        logits_fused = model_fused(ids, cache=None)
        logits_naive = model_naive(ids, cache=None)
        mx.eval(logits_fused, logits_naive)
        diff_attn = float(mx.max(mx.abs(logits_fused - logits_naive)).item())
        self.assertLess(diff_attn, 1e-4)

        with mx.stream(mx.cpu):
            logits_cpu = model_naive(ids, cache=None)
            cache_cpu = model_naive.create_cache()
            _ = model_naive(mx.array([prompt[:4]], dtype=mx.int32), cache=cache_cpu)
            s5_cpu = model_naive(mx.array([[prompt[4]]], dtype=mx.int32), cache=cache_cpu)
            s6_cpu = model_naive(mx.array([[prompt[5]]], dtype=mx.int32), cache=cache_cpu)
            mx.eval(logits_cpu, s5_cpu, s6_cpu)
            self.assertLess(float(mx.max(mx.abs(s5_cpu[0, 0] - logits_cpu[0, 4])).item()), 1e-5)
            self.assertLess(float(mx.max(mx.abs(s6_cpu[0, 0] - logits_cpu[0, 5])).item()), 1e-5)

        cache = model_fused.create_cache()
        prefill_logits = model_fused(mx.array([prompt[:4]], dtype=mx.int32), cache=cache)
        step5_logits = model_fused(mx.array([[prompt[4]]], dtype=mx.int32), cache=cache)
        step6_logits = model_fused(mx.array([[prompt[5]]], dtype=mx.int32), cache=cache)
        mx.eval(prefill_logits, step5_logits, step6_logits)

        diff_step5 = float(mx.max(mx.abs(step5_logits[0, 0] - logits_fused[0, 4])).item())
        diff_step6 = float(mx.max(mx.abs(step6_logits[0, 0] - logits_fused[0, 5])).item())
        self.assertLess(diff_step5, 5e-3)
        self.assertLess(diff_step6, 5e-3)

        emb = model_fused.embed(prompt)
        self.assertEqual(len(emb), cfg.hidden_size)
        norm_sq = sum(x * x for x in emb)
        self.assertAlmostEqual(norm_sq, 1.0, places=4)

    def test_quantized_4bit_forward_and_generate_stream(self) -> None:
        cfg = ModelConfig(
            model_type="qwen2",
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=512,
            tie_word_embeddings=True,
            eos_token_ids=(1,),
            quant_bits=4,
            quant_group_size=32,
        )
        weights = _make_tiny_transformer_weights(cfg, quantize=True)
        model = Transformer(cfg, weights)

        stats = GenerationStats()
        tokens = list(
            generate_stream(
                model,
                prompt_tokens=[3, 8, 15, 22, 9],
                config=SamplerConfig(max_tokens=8, temperature=0.0, prefill_chunk_size=3),
                stats_out=stats,
            )
        )
        self.assertGreater(len(tokens), 0)
        self.assertLessEqual(len(tokens), 8)
        self.assertEqual(stats.prompt_tokens, 5)

    def test_safetensors_header_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.safetensors"
            mx.save_safetensors(str(p), {"w": mx.zeros((4, 8), dtype=mx.float32)})
            header = inspect_safetensors_header(p)
            self.assertIn("w", header)
            self.assertEqual(header["w"]["shape"], [4, 8])
            self.assertEqual(header["w"]["dtype"], "F32")


class TestLocalRAGAndTools(unittest.TestCase):
    def test_hybrid_rag_index_search_and_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "notes.md").write_text(
                "# Apple Silicon Notes\nMLX runs tensor operations directly on Metal unified memory.\n",
                encoding="utf-8",
            )
            (root / "math_utils.py").write_text(
                "def calculate_fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n",
                encoding="utf-8",
            )

            def toy_embed(text: str) -> list[float]:
                vec = [0.0] * 16
                for ch in text.lower():
                    vec[ord(ch) % 16] += 1.0
                return vec

            idx = LocalRAGIndex()
            stats = idx.index_path(root, embed_fn=toy_embed)
            self.assertEqual(stats["files"], 2)
            self.assertTrue(stats["embeddings"])

            hits = idx.search("Metal unified memory", top_k=2, embed_fn=toy_embed)
            self.assertGreaterEqual(len(hits), 1)
            self.assertEqual(hits[0].chunk.path, "notes.md")

            save_path = root / ".idx.json"
            idx.save(save_path)
            reloaded = LocalRAGIndex.load(save_path)
            hits2 = reloaded.search("calculate_fibonacci", top_k=2, embed_fn=toy_embed)
            self.assertEqual(hits2[0].chunk.path, "math_utils.py")

    def test_computer_tools_and_safety(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            denied_tools: list[str] = []

            def approval_cb(name: str, _args: dict) -> bool:
                denied_tools.append(name)
                return False

            reg = ToolRegistry(approval_callback=approval_cb)
            register_python_tool(reg, workspace_dir=ws, requires_approval=False)
            register_filesystem_tools(reg, workspace_dir=ws, require_write_approval=True)
            register_shell_tool(reg, workspace_dir=ws, requires_approval=True)
            register_rag_tools(reg, LocalRAGIndex(), ws / ".idx.json", ws)

            res_py = reg.execute("run_python", {"code": "print(6 * 7)"})
            self.assertTrue(res_py.ok)
            self.assertIn("42", res_py.output)

            res_denied = reg.execute("write_file", {"path": "a.py", "content": "x = 1\n"})
            self.assertFalse(res_denied.ok)
            self.assertTrue(res_denied.denied)
            self.assertIn("write_file", denied_tools)

            reg.auto_approve = True
            self.assertTrue(reg.execute("write_file", {"path": "demo.py", "content": "val = 10\n"}).ok)
            self.assertTrue(
                reg.execute("edit_file", {"path": "demo.py", "old_text": "val = 10", "new_text": "val = 99"}).ok
            )
            read_res = reg.execute("read_file", {"path": "demo.py"})
            self.assertIn("val = 99", read_res.output)
            grep_res = reg.execute("grep_files", {"pattern": "val = 99"})
            self.assertIn("demo.py:1:", grep_res.output)

            escape_res = reg.execute("read_file", {"path": "../../etc/passwd"})
            self.assertFalse(escape_res.ok)
            self.assertIn("escapes workspace", escape_res.output)

            rm_res = reg.execute("run_shell", {"command": "rm -rf /"})
            self.assertIn("Blocked potentially destructive", rm_res.output)
            win_res = reg.execute("run_shell", {"command": "format C: /q"})
            self.assertIn("Blocked potentially destructive", win_res.output)


class TestCrossPlatformBackend(unittest.TestCase):
    def test_backend_detection_and_telemetry(self) -> None:
        backend = detect_backend("auto")
        self.assertIn(backend, ("mlx", "torch"))
        tel = get_device_telemetry(backend)
        self.assertEqual(tel["backend"], backend)
        self.assertTrue(bool(tel["device"]))

    def test_pure_python_safetensors_header_parser(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.safetensors"
            header = json.dumps(
                {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
            ).encode("utf-8")
            p.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 16)
            parsed = inspect_safetensors_header(p)
            self.assertEqual(parsed["w"]["shape"], [2, 2])
            self.assertEqual(parsed["w"]["dtype"], "F32")

    @unittest.skipUnless(HAS_TORCH, "PyTorch backend not installed on this platform")
    def test_torch_transformer_kv_cache_and_safetensors(self) -> None:
        import torch
        from local_agent.engine.torch_backend import (
            TorchTransformer,
            load_safetensors_file_torch,
            torch_generate_stream,
            unpack_affine_quantized,
        )

        torch.manual_seed(42)
        cfg = ModelConfig(
            model_type="qwen2",
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            max_position_embeddings=256,
            tie_word_embeddings=True,
            eos_token_ids=(1,),
        )
        h, inter, nh, nkv, hd, v = 32, 64, 4, 2, 8, 64
        weights: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(v, h) * 0.05,
            "model.norm.weight": torch.ones(h),
        }
        for i in range(2):
            p = f"model.layers.{i}"
            weights[f"{p}.input_layernorm.weight"] = torch.ones(h)
            weights[f"{p}.post_attention_layernorm.weight"] = torch.ones(h)
            weights[f"{p}.self_attn.q_proj.weight"] = torch.randn(nh * hd, h) * 0.05
            weights[f"{p}.self_attn.k_proj.weight"] = torch.randn(nkv * hd, h) * 0.05
            weights[f"{p}.self_attn.v_proj.weight"] = torch.randn(nkv * hd, h) * 0.05
            weights[f"{p}.self_attn.o_proj.weight"] = torch.randn(h, nh * hd) * 0.05
            weights[f"{p}.mlp.gate_proj.weight"] = torch.randn(inter, h) * 0.05
            weights[f"{p}.mlp.up_proj.weight"] = torch.randn(inter, h) * 0.05
            weights[f"{p}.mlp.down_proj.weight"] = torch.randn(h, inter) * 0.05

        model = TorchTransformer(cfg, weights, device=torch.device("cpu"))
        prompt = [4, 11, 23, 7, 19]
        full = model(torch.tensor([prompt], dtype=torch.long))
        cache = model.create_cache()
        _ = model(torch.tensor([prompt[:3]], dtype=torch.long), cache=cache)
        s4 = model(torch.tensor([[prompt[3]]], dtype=torch.long), cache=cache)
        s5 = model(torch.tensor([[prompt[4]]], dtype=torch.long), cache=cache)
        self.assertLess(float(torch.max(torch.abs(s4[0, 0] - full[0, 3])).item()), 1e-2)
        self.assertLess(float(torch.max(torch.abs(s5[0, 0] - full[0, 4])).item()), 1e-2)

        tokens = list(torch_generate_stream(model, prompt, SamplerConfig(max_tokens=4, temperature=0.0)))
        self.assertGreater(len(tokens), 0)

        with tempfile.TemporaryDirectory() as tmp:
            st_path = Path(tmp) / "tiny.safetensors"
            arr = torch.tensor([[1.5, -2.5], [3.0, 4.0]], dtype=torch.float32)
            raw_bytes = arr.numpy().tobytes() if hasattr(arr, "numpy") else struct.pack("<4f", 1.5, -2.5, 3.0, 4.0)
            hdr = json.dumps({"t": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}).encode()
            st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw_bytes)
            loaded, cnt, _ = load_safetensors_file_torch(st_path, torch.device("cpu"))
            self.assertEqual(cnt, 1)
            self.assertTrue(torch.allclose(loaded["t"], arr))

        packed = torch.tensor([[0x76543210]], dtype=torch.int32)
        scales = torch.tensor([[2.0]], dtype=torch.float32)
        biases = torch.tensor([[1.0]], dtype=torch.float32)
        deq = unpack_affine_quantized(packed, scales, biases, bits=4, group_size=8, target_dtype=torch.float32)
        expected = torch.tensor([[1.0 + 2.0 * i for i in range(8)]], dtype=torch.float32)
        self.assertTrue(torch.allclose(deq, expected))


class TestAgentParserAndPrompt(unittest.TestCase):
    def test_parse_standard_tool_call(self) -> None:
        raw = 'Let me calculate that.\n<tool_call>\n{"name": "run_python", "arguments": {"code": "print(1+1)"}}\n</tool_call>'
        parsed = parse_model_output(raw, known_tools=["run_python"])
        self.assertEqual(parsed.text, "Let me calculate that.")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "run_python")
        self.assertEqual(parsed.tool_calls[0].arguments["code"], "print(1+1)")

    def test_parse_multiline_and_missing_quote_tool_call(self) -> None:
        raw = (
            '<tool_call>\n'
            '{"name": "run_python", "arguments": {"code: "def f(x):\n    return x * 2\nprint(f(21))"}}\n'
            '</tool_call>'
        )
        parsed = parse_model_output(raw, known_tools=["run_python"])
        self.assertIsNone(parsed.parse_error)
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "run_python")
        self.assertIn("def f(x):\n    return x * 2", parsed.tool_calls[0].arguments["code"])

    def test_parse_multiple_json_fences_without_corruption(self) -> None:
        raw = (
            '```json\n{"name": "write_file", "arguments": {"path": "calc.py", "content": "def add(a, b):\\n    return a + b\\n"}}\n```\n\n'
            '```json\n{"name": "run_python", "arguments": {"code": "from calc import add\\nprint(add(2, 3))"}}\n```'
        )
        parsed = parse_model_output(raw, known_tools=["write_file", "run_python"])
        self.assertEqual(len(parsed.tool_calls), 2)
        self.assertEqual(parsed.tool_calls[0].name, "write_file")
        self.assertEqual(parsed.tool_calls[0].arguments["content"], "def add(a, b):\n    return a + b\n")
        self.assertEqual(parsed.tool_calls[1].name, "run_python")

    def test_prose_with_python_and_json_example_not_executed(self) -> None:
        raw = (
            'Here is a calculator:\n```python\nprint(1 + 1)\n```\n'
            'You can run it with:\n```json\n{"name": "run_python", "arguments": {"code": "print(1)"}}\n```'
        )
        parsed = parse_model_output(raw, known_tools=["run_python"])
        self.assertEqual(parsed.tool_calls, [])

    def test_parse_fallback_json_fence(self) -> None:
        raw = '```json\n{"name": "list_files", "arguments": {"path": "."}}\n```'
        parsed = parse_model_output(raw, known_tools=["list_files"])
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(parsed.tool_calls[0].name, "list_files")

    def test_chatml_formatting(self) -> None:
        prompt = format_chatml(
            [
                Message("system", "sys"),
                Message("user", "hi"),
                Message("tool", "output=42"),
            ]
        )
        self.assertIn("<|im_start|>system\nsys<|im_end|>", prompt)
        self.assertIn("<tool_response>\noutput=42\n</tool_response>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()
