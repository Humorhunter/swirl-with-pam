import torch
import torch.nn.functional as F
from typing import Dict, Union, Optional, Any, List
from trl import GRPOTrainer
from transformers import DataCollator, LogitsProcessor, LogitsProcessorList
from torch.utils.data import DataLoader, RandomSampler

from data.trajectory_prompts import eoi_id_from_tokenizer
from grpo.logits import FrameEoiLogitsProcessor
from grpo.rollout_order import interleave_generation_chunks
class LiquidImageTokenLogitsProcessor(LogitsProcessor):
    """
    Strictly forces the model to generate ONLY tokens within the image vocabulary range.
    """

    def __init__(self, start_idx: int = 256000, token_count: int = 8192):
        self.start_idx = start_idx
        self.end_idx = start_idx + token_count
        self.filter_value = -float("inf")

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[1] > self.start_idx:
            scores[:, :self.start_idx] = self.filter_value

        if scores.shape[1] > self.end_idx:
            scores[:, self.end_idx:] = self.filter_value

        return scores


class LiquidGRPOTrainer(GRPOTrainer):
    def __init__(self, processing_class, reward_funcs, gen_len=1,
                 data_collator: Optional[DataCollator] = None,
                 reward_weights: Optional[List[float]] = None,
                 ref_model_provider=None, **kwargs):
        requested_beta = 0.0
        if "args" in kwargs:
            kwargs["args"].use_vllm = False
            requested_beta = float(kwargs["args"].beta)
            # We compute KL with RefModelProvider; keep TRL from loading a
            # second full reference model onto the GPU.
            kwargs["args"].beta = 0.0

        super().__init__(processing_class=processing_class, reward_funcs=reward_funcs, **kwargs)

        if "args" in kwargs:
            kwargs["args"].beta = requested_beta
            self.beta = requested_beta

        if data_collator is not None:
            self.data_collator = data_collator

        self.reward_funcs = reward_funcs if isinstance(reward_funcs, list) else [reward_funcs]
        if reward_weights is None:
            reward_weights = [1.0] * len(self.reward_funcs)
        if len(reward_weights) != len(self.reward_funcs):
            raise ValueError("reward_weights length must match reward_funcs")
        self.reward_weights = [float(x) for x in reward_weights]
        self.ref_model_provider = ref_model_provider or self.reward_funcs[0]
        self.image_token_length = 1024
        self.gen_len = gen_len
        self.eoi_id = eoi_id_from_tokenizer(self.processing_class)
        self._audit_generated_tokens = 0
        self._audit_generated_sequences = 0
        self._audit_zero_std_groups = 0
        self._audit_total_groups = 0
        self._audit_unique_plan_sum = 0.0
        self._audit_batches = 0

    def get_train_dataloader(self) -> DataLoader:
        """
        Overridden to return a DataLoader with RandomSampler (Local Shuffle)
        instead of DistributedSampler (which would shard the already-sharded data).
        """
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator

        dataloader_params = {
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "sampler": RandomSampler(train_dataset),
            "drop_last": self.args.dataloader_drop_last,
        }

        return DataLoader(train_dataset, **dataloader_params)




    def _prepare_inputs(
            self, inputs: Dict[str, Union[torch.Tensor, Any]]
    ) -> Dict[str, torch.Tensor]:
        return self._generate_and_score_completions(inputs)

    def _generate_and_score_completions(
            self, inputs: Dict[str, Union[torch.Tensor, Any]]
    ) -> Dict[str, torch.Tensor]:

        device = self.accelerator.device
        prompt_ids = inputs["input_ids"].to(device)
        prompt_mask = inputs["attention_mask"].to(device)
        actions = inputs["action_input_ids"]

        batch_size = prompt_ids.shape[0]
        num_generations = self.num_generations
        chunk_size = getattr(self.args, "chunk_size", 2)

        completion_chunks = []
        logprob_chunks = []


        self.ref_model_provider.to_cpu()
        torch.cuda.empty_cache()

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        was_training = unwrapped_model.training
        unwrapped_model.eval()

        generations_generated = 0
        while generations_generated < num_generations:
            current_n = min(chunk_size, num_generations - generations_generated)

            gen_len_tokens = (self.image_token_length + 1) * self.gen_len
            image_logits_processor = LogitsProcessorList([
                FrameEoiLogitsProcessor(
                    prompt_length=prompt_ids.shape[1],
                    eoi_id=self.eoi_id,
                    start_idx=256000,
                    token_count=8192,
                    frame_token_length=self.image_token_length,
                )
            ])
            gen_kwargs = {
                "max_new_tokens": gen_len_tokens,
                "min_new_tokens": gen_len_tokens,
                "do_sample": True,
                "temperature": 0.75,
                "top_p": 0.96,
                "top_k": 4096,
                "pad_token_id": self.processing_class.pad_token_id,
                "num_return_sequences": current_n,
                "synced_gpus": torch.distributed.is_available() and torch.distributed.is_initialized(),
                "output_logits": True,
                "return_dict_in_generate": True,
                "logits_processor": image_logits_processor,
                "use_cache": True
            }

            try:
                with torch.no_grad():
                    gen_outputs = unwrapped_model.generate(
                        input_ids=prompt_ids,
                        attention_mask=prompt_mask,
                        **gen_kwargs
                    )

                    full_ids = gen_outputs.sequences
                    completion_ids = full_ids[:, prompt_ids.shape[1]:]

                    step_logits = torch.stack(gen_outputs.logits, dim=1)
                    log_probs = F.log_softmax(step_logits, dim=-1)
                    token_log_probs = torch.gather(log_probs, 2, completion_ids.unsqueeze(-1)).squeeze(-1)

                    completion_chunks.append((completion_ids, current_n))
                    logprob_chunks.append((token_log_probs, current_n))

                    del gen_outputs, step_logits, full_ids
            except Exception as e:
                if was_training: unwrapped_model.train()
                raise e

            generations_generated += current_n

        if was_training:
            unwrapped_model.train()

        completion_ids = interleave_generation_chunks(
            completion_chunks, batch_size, self.processing_class.pad_token_id
        )
        completion_log_probs = interleave_generation_chunks(
            logprob_chunks, batch_size, 0.0
        )
        completion_mask = torch.ones_like(completion_ids)


        repeated_prompt_ids = prompt_ids.repeat_interleave(num_generations, dim=0)
        repeated_prompt_mask = prompt_mask.repeat_interleave(num_generations, dim=0)

        repeated_actions = []
        for action in actions:
            for _ in range(num_generations):
                repeated_actions.append(action)


        self.ref_model_provider.to_device()

        all_ref_log_probs = []
        all_rewards = []
        component_sums = {}
        component_counts = {}
        total_items = len(completion_ids)

        for i in range(0, total_items, chunk_size):
            p_chunk = repeated_prompt_ids[i: i + chunk_size]
            pm_chunk = repeated_prompt_mask[i: i + chunk_size]
            c_chunk = completion_ids[i: i + chunk_size]
            a_chunk = repeated_actions[i: i + chunk_size]

            chunk_full_ids = torch.cat([p_chunk, c_chunk], dim=1)
            chunk_c_mask = torch.ones_like(c_chunk)
            chunk_full_mask = torch.cat([pm_chunk, chunk_c_mask], dim=1)

            ref_log_probs_full = self.ref_model_provider.compute_ref_log_probs(
                input_ids=chunk_full_ids,
                attention_mask=chunk_full_mask,
                chunk_size=chunk_size
            )
            start_idx = p_chunk.shape[1] - 1
            ref_lp = ref_log_probs_full[:, start_idx:]
            all_ref_log_probs.append(ref_lp)

            reward_parts = []
            for reward_index, (reward_fn, weight) in enumerate(
                zip(self.reward_funcs, self.reward_weights)
            ):
                if weight == 0:
                    continue
                reward_fn.to_device()
                r_i = reward_fn(
                    prompts=[row for row in p_chunk],
                    completions=[row for row in c_chunk],
                    action_input_ids=a_chunk,
                )
                reward_parts.append(weight * r_i)
                reward_name = getattr(reward_fn, "__name__", type(reward_fn).__name__)
                if reward_name in component_sums:
                    reward_name = f"{reward_name}_{reward_index}"
                component_sums[reward_name] = component_sums.get(
                    reward_name, 0.0
                ) + float(r_i.detach().float().sum().item())
                component_counts[reward_name] = component_counts.get(
                    reward_name, 0
                ) + int(r_i.numel())
                reward_fn.to_cpu()
            if not reward_parts:
                raise RuntimeError("all reward functions have zero weight")
            all_rewards.append(torch.stack(reward_parts, dim=0).sum(dim=0))

        rewards = torch.cat(all_rewards, dim=0)
        ref_log_probs = torch.cat(all_ref_log_probs, dim=0)

        self.ref_model_provider.to_cpu()


        rewards_reshaped = rewards.view(batch_size, num_generations)
        mean_rewards = rewards_reshaped.mean(dim=1, keepdim=True)
        std_rewards = rewards_reshaped.std(dim=1, keepdim=True)
        advantages = (rewards_reshaped - mean_rewards) / (std_rewards + 1e-4)
        advantages = advantages.flatten()

        if self.accelerator.is_main_process:
            self._metrics["train"]["reward_mean"].append(rewards.mean().item())
            self._metrics["train"]["reward_std"].append(std_rewards.mean().item())
            self._metrics["train"]["reward_min"].append(rewards.min().item())
            self._metrics["train"]["reward_max"].append(rewards.max().item())
            self._metrics["train"]["reward_std_between"].append(
                rewards.std().item() if rewards.numel() > 1 else 0.0
            )
            self._metrics["train"]["advantage_abs_mean"].append(
                advantages.abs().mean().item()
            )
            self._metrics["train"]["advantage_std"].append(
                advantages.std().item() if advantages.numel() > 1 else 0.0
            )
            zero_std_mask = (std_rewards < 1e-6).squeeze(1)
            self._metrics["train"]["zero_std_group_fraction"].append(
                (std_rewards < 1e-6).float().mean().item()
            )
            self._audit_zero_std_groups += int(zero_std_mask.sum().item())
            self._audit_total_groups += int(std_rewards.shape[0])
            self._audit_generated_tokens += int(completion_mask.float().sum().item())
            self._audit_generated_sequences += int(completion_mask.shape[0])
            if completion_ids.ndim > 1:
                unique_completions = len(
                    {tuple(row.tolist()) for row in completion_ids}
                )
                unique_fraction = unique_completions / max(1, completion_ids.shape[0])
            else:
                unique_fraction = 0.0
            self._audit_unique_plan_sum += unique_fraction
            self._audit_batches += 1
            self._metrics["train"]["completion_unique_fraction"].append(
                unique_fraction
            )
            self._metrics["train"]["completion_token_length_mean"].append(
                completion_mask.float().sum(dim=1).mean().item()
            )
            for reward_name, total in component_sums.items():
                self._metrics["train"][f"reward_{reward_name}"].append(
                    total / max(1, component_counts[reward_name])
                )
            if self.state.global_step % self.args.logging_steps == 0:
                print(
                    f"[Rollout Debug] Reward: {rewards[0].item():.4f} | First 10 Tokens: {completion_ids[0, :10].tolist()}")

        return {
            "prompt_ids": repeated_prompt_ids,
            "prompt_mask": repeated_prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "rewards": rewards,
            "advantages": advantages,
            "old_per_token_logps": completion_log_probs,
            "ref_per_token_logps": ref_log_probs,
            "num_items_in_batch": completion_mask.sum()
        }








