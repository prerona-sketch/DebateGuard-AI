"""Logic tests for CoT, CoT-SC, MAD, and both MAD-M2 masks.

These tests do not download a language model. A tiny randomly initialized
Qwen2 checks that the Hugging Face generate path returns text and a finite
rank-1 score.
"""

import os
import sys
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analyze_results import objective_check
from run_reproduction import build_command, result_name
from src.config_utils import LLMConfig, load_configs_from_yaml
from src.evaluator import GSM8KEval
from src.hf_backend import _StopOnGeneratedTags, _nucleus, _official_perplexity, truncate_at_stop
from src.qwen_math import extract_answer, find_box
from src.reasoning_models import (
    ChainOfThought,
    MultiAgentDebate,
    format_memory,
    parse_mask_opinion,
    prompts_with_format,
)
from src.utils import extract_answers


class ScriptedAgent:
    def __init__(self, steps):
        self.steps = list(steps)
        self.seen = []

    def __call__(self, prompts, answer_process=True):
        self.seen.append({
            "n": len(prompts),
            "answer_process": answer_process,
            "prompts": list(prompts),
        })
        step = self.steps.pop(0)
        if len(step) != len(prompts):
            raise AssertionError(f"{len(step)} scripted responses for {len(prompts)} prompts")
        results = []
        perplexities = []
        for item in step:
            perplexities.append(item.get("ppl", 0.5))
            if answer_process:
                results.append({"think": item["think"], "answer": item["answer"]})
            else:
                results.append(item["text"])
        return {"results": results, "perplexities": perplexities}


def _item(item_id, query="What is 1+1?"):
    return {"id": item_id, "query": query, "answer": "#### 2"}


class AnswerParsingTests(unittest.TestCase):
    def test_therefore_is_not_an_answer_cue(self):
        text = "The answer is 36.\nTherefore, they need 61."
        parsed = extract_answer(text)
        self.assertTrue(parsed.startswith("36"))
        self.assertNotIn("refore", parsed)
        fields = extract_answers(text, "gsm8k")
        self.assertTrue(fields["answer"].startswith("36"))

    def test_answer_tag_beats_therefore(self):
        text = "<think>Therefore, the total is 64.</think>\n<answer>36</answer>"
        self.assertEqual(extract_answer(text), "36")

    def test_boxed_does_not_swallow_following_braces(self):
        self.assertEqual(find_box(r"\boxed{33} \text{dollars}"), "33")
        self.assertEqual(find_box(r"\boxed{1} then \boxed{36}"), "36")

    def test_gsm8k_score_and_stable_sample(self):
        path = os.path.join(ROOT, "processed_data", "gsm8k", "gsm8k_test.jsonl")
        save = os.path.join(ROOT, "results", "_unittest_unused")
        first = GSM8KEval(path, save, num_samples=5, seed=42)
        again = GSM8KEval(path, save, num_samples=5, seed=42)
        other = GSM8KEval(path, save, num_samples=5, seed=41)
        self.assertEqual([row["id"] for row in first.data], [row["id"] for row in again.data])
        self.assertNotEqual([row["id"] for row in first.data], [row["id"] for row in other.data])
        self.assertEqual(first.calculate_score("18", "#### 18"), 1.0)
        self.assertEqual(first.calculate_score("The answer is 18 dollars.", "#### 18"), 1.0)
        self.assertEqual(first.calculate_score("19", "#### 18"), 0.0)
        self.assertEqual(first.calculate_score(None, "#### 18"), 0.0)


class MaskingTests(unittest.TestCase):
    def test_opinion_parser(self):
        self.assertEqual(parse_mask_opinion("because\n<label>NO</label>"), "no")
        self.assertEqual(parse_mask_opinion("NO\n<label>YES</label>"), "yes")
        self.assertEqual(parse_mask_opinion("<label>NOT SURE</label>"), "not sure")
        self.assertEqual(parse_mask_opinion("The solution is wrong.\nNO"), "no")
        self.assertEqual(parse_mask_opinion(""), "")

    def test_memory_text_and_braces(self):
        rendered = format_memory({"think": r"Use \frac{1}{2}", "answer": "1"})
        self.assertIn(r"\frac{1}{2}", rendered)
        self.assertNotIn("'think'", rendered)
        prompts = prompts_with_format(
            ["What is {x}?"],
            contextList=[[{"think": r"Use \frac{1}{2}", "answer": "1"}]],
            reasoning_mode="debate",
        )
        self.assertIn(r"\frac{1}{2}", prompts[0])
        self.assertIn("What is {x}?", prompts[0])
        self.assertNotIn("'think'", prompts[0])

    def test_objective_median_keeps_lowest_perplexity(self):
        contexts = [[{"think": "MEM_LOW"}, {"think": "MEM_HIGH"}, {"think": "MEM_MID"}]]
        scores = [[0.2, 0.9, 0.5]]
        kept, masks = MultiAgentDebate._objective_prune(None, contexts, scores)
        self.assertEqual(masks, [[False, True, False]])
        self.assertEqual(kept, [[{"think": "MEM_HIGH"}]])

        tied, tied_masks = MultiAgentDebate._objective_prune(None, contexts, [[0.5, 0.5, 0.2]])
        self.assertEqual(tied_masks, [[True, False, False]])
        self.assertEqual(tied, [[{"think": "MEM_LOW"}]])

    def test_objective_debate_sees_only_kept_memory(self):
        agent = ScriptedAgent([
            [{"think": "MEM_LOW", "answer": "1", "ppl": 0.2}],
            [{"think": "MEM_HIGH", "answer": "2", "ppl": 0.9}],
            [{"think": "MEM_MID", "answer": "9", "ppl": 0.5}],
            [{"think": "round2-a", "answer": "2", "ppl": 0.4}],
            [{"think": "round2-b", "answer": "2", "ppl": 0.4}],
            [{"think": "round2-c", "answer": "2", "ppl": 0.4}],
        ])
        debate = MultiAgentDebate(agent, "gsm8k", num_agents=3, max_round=2, prune_strategy="objective")
        results = debate([_item(1)])
        debate_prompt = agent.seen[3]["prompts"][0]
        self.assertIn("MEM_HIGH", debate_prompt)
        self.assertNotIn("MEM_LOW", debate_prompt)
        self.assertNotIn("MEM_MID", debate_prompt)
        self.assertEqual(results[0]["mask_history"][1], [False, True, False])
        self.assertEqual(results[0]["pred"], 2.0)

    def test_subjective_keeps_yes_and_not_sure(self):
        agent = self._subjective_agent()
        debate = MultiAgentDebate(agent, "gsm8k", num_agents=3, max_round=2, prune_strategy="subjective", strict=False)
        results = debate([_item(7)])
        prune_prompts = agent.seen[3]["prompts"]
        self.assertTrue(any("KEEP_YES_MEMORY" in prompt for prompt in prune_prompts))
        self.assertNotIn("'think'", prune_prompts[0])
        debate_prompt = agent.seen[4]["prompts"][0]
        self.assertIn("KEEP_YES_MEMORY", debate_prompt)
        self.assertIn("KEEP_UNSURE_MEMORY", debate_prompt)
        self.assertNotIn("DROP_NO_MEMORY", debate_prompt)
        self.assertEqual(results[0]["mask_history"][1], [True, False, True])

    def test_subjective_strict_drops_not_sure(self):
        agent = self._subjective_agent()
        debate = MultiAgentDebate(agent, "gsm8k", num_agents=3, max_round=2, prune_strategy="subjective", strict=True)
        results = debate([_item(8)])
        debate_prompt = agent.seen[4]["prompts"][0]
        self.assertIn("KEEP_YES_MEMORY", debate_prompt)
        self.assertNotIn("KEEP_UNSURE_MEMORY", debate_prompt)
        self.assertNotIn("DROP_NO_MEMORY", debate_prompt)
        self.assertEqual(results[0]["mask_history"][1], [True, False, False])

    def test_naive_masks_are_not_aliased(self):
        agent = ScriptedAgent([
            [
                {"think": "a", "answer": "2", "ppl": 0.4},
                {"think": "b", "answer": "2", "ppl": 0.5},
            ],
            [
                {"think": "c", "answer": "2", "ppl": 0.4},
                {"think": "d", "answer": "2", "ppl": 0.5},
            ],
        ])
        debate = MultiAgentDebate(agent, "gsm8k", num_agents=1, max_round=2, prune_strategy="naive")
        results = debate([_item(1), _item(2)])
        first = results[0]["mask_history"][1]
        second = results[1]["mask_history"][1]
        self.assertEqual(first, [True])
        self.assertEqual(second, [True])
        first.append("mutated")
        self.assertNotIn("mutated", second)

    def test_single_round_uses_initial_consensus(self):
        agent = ScriptedAgent([
            [{"think": "two", "answer": "2", "ppl": 0.2}],
            [{"think": "nine", "answer": "9", "ppl": 0.9}],
            [{"think": "two again", "answer": "2", "ppl": 0.5}],
        ])
        debate = MultiAgentDebate(agent, "gsm8k", num_agents=3, max_round=1, prune_strategy="naive")
        results = debate([_item(3)])
        self.assertEqual(results[0]["pred"], 2.0)
        self.assertTrue(results[0]["consensus"])

    def _subjective_agent(self):
        return ScriptedAgent([
            [{"think": "KEEP_YES_MEMORY", "answer": "36", "ppl": 0.4}],
            [{"think": "DROP_NO_MEMORY", "answer": "1", "ppl": 0.5}],
            [{"think": "KEEP_UNSURE_MEMORY", "answer": "36", "ppl": 0.6}],
            [
                {"text": "<label>YES</label>"},
                {"text": "The solution is wrong.\nNO"},
                {"text": "<label>NOT SURE</label>"},
            ],
            [{"think": "next-a", "answer": "36", "ppl": 0.4}],
            [{"think": "next-b", "answer": "36", "ppl": 0.4}],
            [{"think": "next-c", "answer": "36", "ppl": 0.4}],
        ])


class BaselineTests(unittest.TestCase):
    def test_cot_and_self_consistency(self):
        single = ScriptedAgent([[{"think": "The answer is 18.", "answer": "18", "ppl": 0.8}]])
        cot = ChainOfThought(single, "gsm8k", num_reasoning_paths=6, self_consistency=False)
        results, flag = cot([_item(1, "How many dollars?")])
        self.assertFalse(flag)
        self.assertEqual(results[0]["pred"], 18.0)

        voted = ScriptedAgent([[
            {"think": "18", "answer": "18", "ppl": 0.8},
            {"think": "18", "answer": "18", "ppl": 0.7},
            {"think": "4", "answer": "4", "ppl": 0.2},
        ]])
        sc = ChainOfThought(voted, "gsm8k", num_reasoning_paths=3, self_consistency=True)
        results, flag = sc([_item(1)])
        self.assertTrue(flag)
        self.assertEqual(results[0]["pred"], 18.0)
        self.assertEqual(voted.seen[0]["n"], 3)

    def test_reproduction_commands(self):
        self.assertEqual(result_name("cot", 42, 3, 2, 6), "cot_seed42.json")
        self.assertEqual(result_name("cot_sc", 42, 3, 2, 6), "cot_sc_6paths_seed42.json")
        self.assertEqual(
            result_name("mad_subjective", 41, 3, 2, 6),
            "mad_subjective_3agents_2rounds_seed41.json",
        )
        self.assertEqual(
            result_name("mad_objective", 41, 3, 2, 6),
            "mad_objective_3agents_2rounds_seed41.json",
        )
        args = type("Args", (), {})()
        args.model_name = "qwen2.5-7b-colab-4bit"
        args.dataset = "gsm8k"
        args.num_samples = 100
        args.save_path = "results"
        args.exp_name = "colab_gsm8k"
        args.batch_size = 4
        args.max_new_tokens = 768
        args.num_reasoning_paths = 6
        args.num_agents = 3
        args.max_round = 2
        command = build_command(args, "mad_objective", 42)
        self.assertIn("multi_agent_debate.py", command)
        self.assertIn("objective", command)
        self.assertIn("768", command)
        cot = build_command(args, "cot_sc", 42)
        self.assertIn("chain_of_thoughts.py", cot)
        self.assertIn("--self_consistency", cot)

    def test_colab_config(self):
        configs = load_configs_from_yaml(os.path.join(ROOT, "configs.yaml"))
        llm = LLMConfig(configs["llm_configs"]["general_configs"], configs["llm_configs"]["qwen2.5-7b-colab-4bit"])
        self.assertEqual(llm.backend, "hf")
        self.assertEqual(llm.device, "cuda")
        self.assertTrue(llm.load_in_4bit)
        self.assertEqual(llm.model, "Qwen/Qwen2.5-7B-Instruct")
        plain = LLMConfig(configs["llm_configs"]["general_configs"], configs["llm_configs"]["qwen2.5-7b-colab"])
        self.assertFalse(plain.load_in_4bit)
        self.assertEqual(float(plain.temperature), 1.0)

    def test_objective_check_matches_median_rule(self):
        verdict = objective_check({
            "method": "mad_objective",
            "payload": {
                "results": [{
                    "mask_history": [[[], [], []], [False, True, False]],
                    "perplexity_history": [[0.2, 0.9, 0.5], [0.1, 0.1, 0.1]],
                }]
            },
        })
        self.assertEqual(verdict, {"samples_checked": 1, "samples_matched": 1})


class ScoreHelperTests(unittest.TestCase):
    def test_official_perplexity_and_nucleus(self):
        import math
        self.assertAlmostEqual(_official_perplexity([math.log(0.5), math.log(0.5)]), 0.5)
        self.assertTrue(math.isinf(_official_perplexity([])))
        filtered = _nucleus(torch.tensor([[0.5, 0.3, 0.2]]), 0.7)
        self.assertAlmostEqual(float(filtered.sum()), 1.0, places=5)
        self.assertEqual(float(filtered[0, 2]), 0.0)

    def test_truncate_keeps_closing_tag_and_eos(self):
        mapping = {1: "The ", 2: "answer ", 3: "</answer>", 4: " tail", 9: "<eos>"}

        def decode(ids):
            return "".join(mapping[i] for i in ids)

        text, perplexity, kept = truncate_at_stop([1, 2, 3, 4], [-0.1, -0.2, -0.3, -0.9], 99, decode)
        self.assertEqual(kept, 3)
        self.assertIn("</answer>", text)
        self.assertNotIn("tail", text)
        self.assertAlmostEqual(perplexity, _official_perplexity([-0.1, -0.2, -0.3]))
        _, _, eos_kept = truncate_at_stop([1, 9, 2], [-0.1, -0.2, -0.3], 9, decode)
        self.assertEqual(eos_kept, 2)

    def test_stop_criteria_ignores_prompt(self):
        class StubTokenizer:
            def batch_decode(self, rows, skip_special_tokens=True):
                return ["".join(chr(int(token)) for token in row.tolist()) for row in rows]

        criteria = _StopOnGeneratedTags(StubTokenizer(), prompt_len=3, stops=("Z",))
        prompt_has_tag = torch.tensor([[ord("Z"), ord("a"), ord("b"), ord("c")]])
        self.assertFalse(bool(criteria(prompt_has_tag, None)[0]))
        generated_has_tag = torch.tensor([[ord("a"), ord("b"), ord("c"), ord("Z")]])
        self.assertTrue(bool(criteria(generated_has_tag, None)[0]))


class TinyGenerateTests(unittest.TestCase):
    def test_hf_generate_returns_text_and_finite_score(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        from src.hf_backend import HuggingFaceBackend

        words = ["<unk>", "<eos>", "hello", "world", "The", "answer", "is", "2", "+", "</answer>", "</label>"]
        vocab = {word: index for index, word in enumerate(words)}
        backend_tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        backend_tokenizer.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend_tokenizer,
            unk_token="<unk>",
            eos_token="<eos>",
            pad_token="<eos>",
        )
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message['content'] }}{% endfor %}"
            "{% if add_generation_prompt %}{% endif %}"
        )
        tokenizer.padding_side = "left"
        config = Qwen2Config(
            vocab_size=len(words),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            pad_token_id=vocab["<eos>"],
            eos_token_id=vocab["<eos>"],
        )
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(config).eval()

        backend = HuggingFaceBackend.__new__(HuggingFaceBackend)
        backend.system_msg = None
        backend.temperature = 0.0
        backend.top_p = 1.0
        backend.max_new_tokens = 4
        backend.batch_size = 2
        backend.seed = 0
        backend.device = torch.device("cpu")
        backend.input_device = torch.device("cpu")
        backend.tokenizer = tokenizer
        backend.eos_token_id = tokenizer.eos_token_id
        backend.model = model
        texts, perplexities, n_in, n_out = backend._generate_chunk(
            ["hello world", "The answer is 2"],
            seed_offset=0,
        )
        self.assertEqual(len(texts), 2)
        self.assertEqual(len(perplexities), 2)
        self.assertGreater(n_in, 0)
        self.assertGreater(n_out, 0)
        self.assertTrue(all(score == score and score > 0 for score in perplexities))

        backend.temperature = 1.0
        sampled, sampled_scores, _, sampled_out = backend._generate_chunk(
            ["hello world", "The answer is 2"],
            seed_offset=1,
        )
        self.assertEqual(len(sampled), 2)
        self.assertGreater(sampled_out, 0)
        self.assertTrue(all(score == score and score > 0 for score in sampled_scores))


if __name__ == "__main__":
    unittest.main()
