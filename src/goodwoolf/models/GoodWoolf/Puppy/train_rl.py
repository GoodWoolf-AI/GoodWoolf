"""Reinforcement learning for the Puppy model."""

import argparse
import os
import sys
import time
from contextlib import nullcontext

import torch

from goodwoolf.utils import training
from goodwoolf.utils.converse import generation_budget
from goodwoolf.utils.data import RLDataLoader, load_data
from goodwoolf.utils.models import load_config, load_model, model_name_from_path
from goodwoolf.utils.system import model_path


def rl_loss(logp, targets, rewards, scale):
    advantages = rewards - rewards.mean()
    pg_obj = (logp * advantages.unsqueeze(-1)).sum()
    num_valid = (targets >= 0).sum().clamp(min=1)
    return -(pg_obj / (num_valid * scale))


class Trainer:
    def __init__(self, model_config, tokenizer, train_config):
        self.train_config = train_config
        self.tokenizer = tokenizer

        has_cuda = torch.cuda.is_available()
        self.device = train_config.device or ("cuda" if has_cuda else "cpu")
        self.device_type = "cuda" if "cuda" in self.device and has_cuda else "cpu"
        compute_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[train_config.dtype]
        self.ctx = nullcontext() if self.device_type == "cpu" else torch.amp.autocast(
            device_type=self.device_type,
            dtype=compute_dtype,
        )

        if has_cuda:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(1337)

        self.tokenizer = tokenizer
        self.train_dataset = load_data(train_config.data_name, train_config.train_split)
        self.val_loader = RLDataLoader(
            load_data(train_config.data_name, train_config.val_split),
            tokenizer,
        )
        self.train_loader = RLDataLoader(self.train_dataset, tokenizer)
        self.epoch = 0

        ckpt = None
        if os.path.exists(train_config.checkpoint_path):
            print(f"Resuming model from {train_config.checkpoint_path}", file=sys.stderr)
            self.model = load_model(train_config.model_name, train_config.checkpoint_path)
            ckpt = torch.load(train_config.checkpoint_path, map_location="cpu")
        elif os.path.exists(train_config.load_model):
            print(f"Initializing model from {train_config.load_model}", file=sys.stderr)
            self.model = load_model(train_config.model_name, train_config.load_model)
        else:
            print("Training requires initial weights (checkpoint or safetensors)", file=sys.stderr)
            sys.exit(1)

        self.update_count = 0
        self.example_idx = 0
        self.token_count = 0
        if ckpt is not None:
            self.update_count = ckpt.get("update_count", ckpt.get("step", 0))
            self.example_idx = ckpt.get("example_idx", 0)
            self.token_count = ckpt.get("token_count", 0)
            self.epoch = ckpt.get("epoch", 0)
            if "loader_state" in ckpt:
                self.train_loader.load_state_dict(ckpt["loader_state"])
            else:
                self.train_loader = RLDataLoader(self.train_dataset, tokenizer)
                print("Checkpoint has no data stream state; restarting data stream", file=sys.stderr)

        print(
            f"{train_config.data_name} RL: {train_config.num_epochs} epochs",
            file=sys.stderr,
        )

        self.model.to(self.device)
        if self.device_type == "cuda":
            self.model.to(dtype=compute_dtype)

        self.pad_token_id = tokenizer.encode_special("<|assistant_end|>")
        self.optimizer = self.configure_optimizers(model_config)
        if ckpt is not None and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.apply_lr(self.progress())

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"number of parameters: {n_params / 1e6:.2f}M", file=sys.stderr)

    def configure_optimizers(self, model_config):
        n_embd = getattr(model_config, "n_embd", None)
        if n_embd is None:
            n_embd = int(getattr(model_config, "depth", 12)) * int(getattr(model_config, "aspect_ratio", 64))
        scale = (n_embd / 768) ** -0.5
        tc = self.train_config
        params = dict(self.model.named_parameters())
        groups = []

        def add(names, lr, betas=(0.9, 0.95), weight_decay=0.0):
            names = [name for name in names if name in params]
            if names:
                groups.append({
                    "params": [params[name] for name in names],
                    "lr": lr,
                    "betas": betas,
                    "eps": 1e-10,
                    "weight_decay": weight_decay,
                    "initial_lr": lr,
                })

        add(["lm_head.weight"], tc.unembedding_lr * scale, weight_decay=tc.weight_decay)
        add(["transformer.wte.weight"], tc.embedding_lr * scale, weight_decay=tc.weight_decay)
        add(
            [name for name in params if name.startswith("value_embeds.")],
            tc.embedding_lr * scale * 0.5,
            weight_decay=tc.weight_decay,
        )
        add(["resid_lambdas"], 0.005 * scale, betas=(0.9, 0.999))
        add(["x0_lambdas"], 0.5, betas=(0.9, 0.999))
        add(["smear_gate.weight", "smear_lambda", "backout_lambda"], 0.2, betas=(0.9, 0.999))

        matrix_names = []
        for name in params:
            if params[name].ndim >= 2:
                if any(part in name for part in ("lm_head", "wte", "value_embeds", "smear_gate")):
                    continue
                matrix_names.append(name)
        add(matrix_names, tc.matrix_lr * scale)

        scalar_names = [
            name for name in params
            if params[name].ndim < 2
            and name not in {"resid_lambdas", "x0_lambdas", "smear_lambda", "backout_lambda"}
        ]
        add(scalar_names, tc.matrix_lr * scale)

        for group in groups:
            group["lr"] *= tc.init_lr_frac
            group["initial_lr"] = group["lr"]
        return torch.optim.AdamW(groups, fused=self.device_type == "cuda")

    def apply_lr(self, progress):
        multiplier = max(0.0, 1.0 - progress)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] * multiplier
        return multiplier

    def tokens_exhausted(self):
        tc = self.train_config
        return tc.num_tokens is not None and self.token_count >= tc.num_tokens

    def progress(self):
        tc = self.train_config
        if tc.num_tokens is not None:
            return min(self.token_count / tc.num_tokens, 1.0)
        return min(self.epoch / tc.num_epochs, 1.0)

    def sample_rollout(self, update):
        tc = self.train_config
        prompt_ids, answer = self.train_loader.next_batch()
        new_tokens = generation_budget(self.model, len(prompt_ids), tc.max_new_tokens)
        example_idx = self.example_idx
        self.example_idx += 1
        self.model.eval()

        sequences, masks = [], []
        num_sampling_steps = (tc.num_samples + tc.device_batch_size - 1) // tc.device_batch_size
        for sampling_step in range(num_sampling_steps):
            sample_count = min(tc.device_batch_size, tc.num_samples - sampling_step * tc.device_batch_size)
            seed = (update * 1000003 + example_idx * 9176 + sampling_step) & 0x7FFFFFFF
            sample_sequences, sample_masks = self.model.generate(
                self.tokenizer,
                prompt_ids,
                num_samples=sample_count,
                max_new_tokens=new_tokens,
                temperature=tc.temperature,
                top_k=tc.top_k,
                seed=seed,
            )
            sequences.extend(sample_sequences)
            masks.extend(sample_masks)

        rewards = [
            training.reward(
                answer,
                self.tokenizer.decode(sequence[len(prompt_ids):]),
            )
            for sequence in sequences
        ]
        inputs, targets = training.pack_rollout(sequences, masks, self.pad_token_id, self.device)
        reward_tensor = torch.tensor(rewards, dtype=torch.float, device=self.device)
        return inputs, targets, reward_tensor, sequences

    @torch.no_grad()
    def evaluate(self, update):
        tc = self.train_config
        self.model.eval()
        k_max = min(tc.device_batch_size, tc.num_samples)
        passk = [0.0] * k_max
        num_examples = 0

        for example_idx in range(tc.eval_examples):
            tokens, answer = self.val_loader.next_batch()
            new_tokens = generation_budget(self.model, len(tokens), tc.max_new_tokens)
            seed = (update * 1000003 + example_idx) & 0x7FFFFFFF
            sequences, _ = self.model.generate(
                self.tokenizer,
                tokens,
                num_samples=k_max,
                max_new_tokens=new_tokens,
                temperature=tc.temperature,
                top_k=tc.top_k,
                seed=seed,
            )
            outcomes = [
                training.evaluate(
                    answer,
                    self.tokenizer.decode(sequence[len(tokens):]),
                )
                for sequence in sequences
            ]
            for k in range(1, k_max + 1):
                passk[k - 1] += float(any(outcomes[:k]))
            num_examples += 1

        if num_examples == 0:
            return
        passk = [value / num_examples for value in passk]
        print(
            f"update {update}: " + ", ".join(f"pass@{k}: {value:.4f}" for k, value in enumerate(passk, 1)),
            file=sys.stderr,
        )

    def save_checkpoint(self, last_update=False):
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "token_count": self.token_count,
            "epoch": self.epoch,
            "example_idx": self.example_idx,
            "last_update": last_update,
            "loader_state": self.train_loader.state_dict(),
        }
        parent = os.path.dirname(self.train_config.checkpoint_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(checkpoint, self.train_config.checkpoint_path)
        print(f"checkpoint saved to {self.train_config.checkpoint_path}", file=sys.stderr)

    def train(self):
        tc = self.train_config
        t0 = time.time()

        while self.epoch < tc.num_epochs and not self.tokens_exhausted():
            self.train_loader = RLDataLoader(self.train_dataset, self.tokenizer)
            update = self.update_count
            multiplier = self.apply_lr(self.progress())
            if tc.eval_every > 0 and update % tc.eval_every == 0:
                self.evaluate(update)

            rewards_list, sequence_lengths = [], []
            for _ in range(tc.logical_batch_size):
                if self.train_loader.done:
                    break
                inputs_all, targets_all, rewards_all, sequences = self.sample_rollout(update)
                self.model.train()
                num_passes = (inputs_all.size(0) + tc.device_batch_size - 1) // tc.device_batch_size
                for pass_idx in range(num_passes):
                    b0 = pass_idx * tc.device_batch_size
                    b1 = min(b0 + tc.device_batch_size, inputs_all.size(0))
                    inputs = inputs_all[b0:b1]
                    targets = targets_all[b0:b1]
                    rewards = rewards_all[b0:b1]
                    with self.ctx:
                        logp = -self.model(
                            input_ids=inputs,
                            labels=targets,
                            loss_reduction="none",
                        ).loss.view_as(inputs)
                    loss = rl_loss(logp, targets, rewards, num_passes * tc.logical_batch_size)
                    loss.backward()
                rewards_list.append(rewards_all.mean().item())
                sequence_lengths.extend(len(sequence) for sequence in sequences)
                self.token_count += int((targets_all >= 0).sum().item())

            if not rewards_list:
                break
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.update_count += 1
            update = self.update_count

            mean_reward = sum(rewards_list) / len(rewards_list)
            mean_length = sum(sequence_lengths) / len(sequence_lengths)
            if update % tc.log_interval == 0:
                print(
                    f"update {update}: reward {mean_reward:.4f}, "
                    f"length {mean_length:.2f}, lr scale {multiplier:.4f}, "
                    f"time {(time.time() - t0) * 1000:.2f}ms",
                    file=sys.stderr,
                )
            t0 = time.time()

            if self.train_loader.done:
                self.epoch += 1

            done = self.epoch >= tc.num_epochs or self.tokens_exhausted()
            if tc.save_every > 0 and ((update > 0 and update % tc.save_every == 0) or done):
                self.save_checkpoint(last_update=done)
            if done:
                break


def main(argv=None):
    default_model_name = model_name_from_path(__file__)
    default_model_path = model_path(default_model_name)
    default_checkpoint_path = f"{default_model_path}/chpt_rl.pt"

    parser = argparse.ArgumentParser(description="Reinforcement learning for the Puppy model")
    parser.add_argument("--load-model", default=default_model_path, help="Path to model weights")
    parser.add_argument("--checkpoint-path", default=default_checkpoint_path)
    parser.add_argument(
        "--data-name",
        default="openai/gsm8k",
        help="Dataset with answer records (e.g. openai/gsm8k)",
    )
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--val-split", default="test")
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--logical-batch-size", type=int, default=16)
    parser.add_argument("--batch-size", "--device-batch-size", dest="device_batch_size", type=int, default=8)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--embedding-lr", type=float, default=0.2)
    parser.add_argument("--unembedding-lr", type=float, default=0.004)
    parser.add_argument("--matrix-lr", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--init-lr-frac", type=float, default=0.05)
    parser.add_argument("--eval-every", type=int, default=60)
    parser.add_argument("--eval-examples", type=int, default=400)
    parser.add_argument("--save-every", type=int, default=60)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--device", default="")
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)
    args.model_name = default_model_name
    if args.num_epochs <= 0:
        parser.error("--num-epochs must be positive")
    if args.num_tokens is not None and args.num_tokens <= 0:
        parser.error("--num-tokens must be positive")
    if args.logical_batch_size <= 0:
        parser.error("--logical-batch-size must be positive")
    if args.device_batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.eval_examples <= 0:
        parser.error("--eval-examples must be positive")

    configs = load_config(args.model_name)
    Trainer(configs["model"], configs["tokenizer"], args).train()


if __name__ == "__main__":
    main()
