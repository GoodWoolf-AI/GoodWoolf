import argparse
import os
import sys
import time

import torch

from goodwoolf.utils import training
from goodwoolf.utils.data import NTPDataLoader, load_data
from goodwoolf.utils.models import load_config, model_name_from_path
from goodwoolf.utils.system import model_path
from goodwoolf.utils.training import (
    configure_optimizers,
    get_lr,
    load_model_state,
    make_context,
    resolve_device,
    set_lr,
)


class Trainer:
    def __init__(self, model_config, tokenizer, train_config):
        self.train_config = train_config
        self.tokenizer = tokenizer
        self.device, self.device_type = resolve_device(train_config)
        self.compute_dtype, self.ctx = make_context(self.device_type, train_config.dtype)

        if self.device_type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(1337)

        if tokenizer is None:
            print(f"Tokenizer not found for {train_config.model_name}", file=sys.stderr)
            sys.exit(1)

        self.block_size = int(model_config.max_position_embeddings)
        self.token_bytes = training.load_token_bytes(train_config.model_name, self.device)
        train_dataset = load_data(train_config.data_name, split="train")
        val_dataset = load_data(train_config.data_name, split="val")
        if len(train_dataset) == 0 or len(val_dataset) == 0:
            raise ValueError(f"Dataset {train_config.data_name} is missing train/val documents")
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.loader_kwargs = dict(
            tokenizer=tokenizer,
            batch_size=train_config.batch_size,
            block_size=self.block_size,
            device=self.device,
            device_type=self.device_type,
            buffer_size=train_config.buffer_size,
            tokenizer_batch_size=train_config.tokenizer_batch_size,
        )
        self.train_loader = NTPDataLoader(train_dataset, **self.loader_kwargs)
        self.epoch = 0

        self.model, checkpoint = load_model_state(
            train_config.model_name,
            train_config.load_model,
            train_config.checkpoint_path,
        )
        self.best_val_bpb = checkpoint.get("best_val_bpb", checkpoint.get("best_val_loss", float("inf"))) if checkpoint else float("inf")
        self.update_count = checkpoint.get("update_count", checkpoint.get("iter_num", 0)) if checkpoint else 0
        self.examples_consumed = checkpoint.get("examples_consumed", 0) if checkpoint else 0
        self.token_count = checkpoint.get("token_count", 0) if checkpoint else 0
        if checkpoint:
            self.epoch = checkpoint.get("epoch", 0)
            if "loader_state" in checkpoint:
                self.train_loader.load_state_dict(checkpoint["loader_state"])
            else:
                self.train_loader = NTPDataLoader(train_dataset, **self.loader_kwargs)
                print("Checkpoint has no data stream state; restarting data stream", file=sys.stderr)

        self.model.to(self.device)
        if self.device_type == "cuda":
            self.model.to(dtype=self.compute_dtype)
        self.scaler = torch.amp.GradScaler(self.device_type, enabled=(train_config.dtype == "float16"))
        self.optimizer = configure_optimizers(self.model, train_config, self.device_type)
        if checkpoint and "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        if train_config.compile and self.device_type == "cuda":
            self.model = torch.compile(self.model)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"number of parameters: {n_params / 1e6:.2f}M", file=sys.stderr)

    def evaluate(self):
        self.model.eval()
        results = {}
        for split, dataset in (("train", self.train_dataset), ("val", self.val_dataset)):
            loader = NTPDataLoader(dataset, **self.loader_kwargs)

            def batches(source=loader):
                for _ in range(self.train_config.eval_iters):
                    batch = source.next_update_batch()
                    if batch is None:
                        break
                    yield batch[0], batch[1]

            results[split] = training.evaluate_bpb(
                self.model,
                batches(),
                self.train_config.eval_iters,
                self.token_bytes,
                self.ctx,
            )
        self.model.train()
        return results

    def tokens_exhausted(self):
        tc = self.train_config
        return tc.num_tokens is not None and self.token_count >= tc.num_tokens

    def progress(self):
        tc = self.train_config
        if tc.num_tokens is not None:
            return min(self.token_count / tc.num_tokens, 1.0)
        return min(self.epoch / tc.num_epochs, 1.0)

    def save_checkpoint(self, last_update=False):
        checkpoint = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "examples_consumed": self.examples_consumed,
            "token_count": self.token_count,
            "epoch": self.epoch,
            "best_val_bpb": self.best_val_bpb,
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
        self.model.train()
        while self.epoch < tc.num_epochs and not self.tokens_exhausted():
            self.train_loader = NTPDataLoader(self.train_dataset, **self.loader_kwargs)
            progress = self.progress()
            lr = get_lr(progress, tc) if tc.decay_lr else tc.learning_rate
            set_lr(self.optimizer, lr)

            update = self.update_count
            if tc.eval_interval > 0 and update % tc.eval_interval == 0:
                metrics = self.evaluate()
                print(
                    f"update {update}: train bpb {metrics['train']:.4f}, val bpb {metrics['val']:.4f}",
                    file=sys.stderr,
                )
                if tc.always_save_checkpoint or metrics["val"] < self.best_val_bpb:
                    self.best_val_bpb = metrics["val"]
                    self.save_checkpoint(False)

            pending_examples = 0
            micro_batches = 0
            loss_value = None
            while pending_examples < tc.logical_batch_size:
                batch = self.train_loader.next_update_batch(max_examples=tc.logical_batch_size - pending_examples)
                if batch is None:
                    if micro_batches == 0:
                        break
                    raise RuntimeError("NTP data stream ended before the update boundary")
                inputs, targets, docs_used, _ = batch
                losses = training.token_losses(self.model, inputs, targets, self.ctx)
                loss = training.masked_mean(losses, targets)
                self.scaler.scale(loss).backward()
                pending_examples += docs_used
                self.examples_consumed += docs_used
                self.token_count += int((targets >= 0).sum().item())
                micro_batches += 1
                loss_value = loss.detach()
                if self.tokens_exhausted():
                    break
            if micro_batches == 0:
                break
            training.finish_gradient_update(
                self.scaler,
                self.optimizer,
                self.model.parameters(),
                tc.grad_clip,
                micro_batches,
            )
            self.update_count += 1
            update = self.update_count
            if self.train_loader.done:
                self.epoch += 1
            finish = self.epoch >= tc.num_epochs or self.tokens_exhausted()

            if finish and tc.eval_interval > 0:
                metrics = self.evaluate()
                print(
                    f"update {update}: train bpb {metrics['train']:.4f}, val bpb {metrics['val']:.4f}",
                    file=sys.stderr,
                )
                if tc.always_save_checkpoint or metrics["val"] < self.best_val_bpb:
                    self.best_val_bpb = metrics["val"]

            if update % tc.log_interval == 0:
                elapsed = (time.time() - t0) * 1000
                print(f"update {update}: loss {loss_value.item():.4f}, time {elapsed:.2f}ms", file=sys.stderr)
            t0 = time.time()
            if finish:
                self.save_checkpoint(last_update=True)
                break


def main(argv=None):
    default_model_name = model_name_from_path(__file__)
    default_model_path = model_path(default_model_name)
    parser = argparse.ArgumentParser(description="Pretrain an HF model")
    parser.add_argument("--load-model", default=default_model_path)
    parser.add_argument("--checkpoint-path", default=f"{default_model_path}/chpt.pt")
    parser.add_argument("--data-name", default="nvidia/climbmix")
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--num-tokens", type=int, default=None)
    parser.add_argument("--logical-batch-size", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--buffer-size", type=int, default=1000)
    parser.add_argument("--tokenizer-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=3e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--warmdown-ratio", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--decay-lr", action="store_true", default=True)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--eval-iters", type=int, default=100)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--always-save-checkpoint", action="store_true", default=True)
    parser.add_argument("--device", default="")
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args(argv)
    args.model_name = default_model_name
    if args.num_epochs <= 0:
        parser.error("--num-epochs must be positive")
    if args.num_tokens is not None and args.num_tokens <= 0:
        parser.error("--num-tokens must be positive")
    if args.logical_batch_size <= 0:
        parser.error("--logical-batch-size must be positive")
    configs = load_config(args.model_name)
    Trainer(configs["model"], configs["tokenizer"], args).train()


if __name__ == "__main__":
    main()
