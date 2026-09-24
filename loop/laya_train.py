"""Fine-tune Laya on (board, move) examples, with the runner's exact prompt.

The `laya` package has no training API, so this trains its PyTorch model directly:
cross-entropy on the labelled move over the four option markers (U, D, L, R),
AdamW, encoder at `lr` and decision head at 10x. Used by scripts/distill.py
(offline) and loop/laya_trainer.py (live, from the positions table).
"""
import glob
import json
import os
import random
import shutil
import time

from loop.decider import QUESTIONS, laya_state

HUB_ID = "convaiinnovations/laya"
TEMP_MIN, TEMP_MAX = 0.5, 5.0


class LayaTrainer:
    def __init__(self, model=HUB_ID, device=None, lr=2e-5, batch=32, seed=0):
        import laya
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        self.agent = laya.load(model, device=device)
        self.model, self.device = self.agent.model, self.agent.device
        self.batch = batch
        self.opt = torch.optim.AdamW([
            {"params": self.model.encoder.parameters(), "lr": lr},
            {"params": [p for n, p in self.model.named_parameters() if not n.startswith("encoder.")],
             "lr": lr * 10},
        ], weight_decay=0.01)
        self.base_lrs = [g["lr"] for g in self.opt.param_groups]
        self.steps_done = 0

    def encode(self, rows):
        """(board exponents in canonical orientation, move char) -> tokenized items."""
        ids = ["move"]
        internal = {"move": self.agent._to_internal(QUESTIONS["move"])}
        order = list(QUESTIONS["move"]["criteria"])  # marker order: U, D, L, R
        out = []
        for board, move in rows:
            item = self.agent._encode_state(laya_state(board), ids, internal)[0]
            item["label"] = order.index(move)
            out.append(item)
        return out

    def _batches(self, items, bs, shuffle):
        from laya.common import collate_items
        idx = list(range(len(items)))
        if shuffle:
            random.shuffle(idx)
        for s in range(0, len(idx), bs):
            b = collate_items([[items[i]] for i in idx[s:s + bs]], self.agent.tok.pad_token_id)
            keys = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
            yield {k: b[k].to(self.device) for k in keys}, b["label"].to(self.device)

    def accuracy(self, items):
        """Share of items where Laya's top option is the label."""
        if not items:
            return None
        self.model.eval()
        right = 0
        with self.torch.no_grad():
            for x, y in self._batches(items, 64, False):
                logits, _ = self.model(**x)
                right += (logits.argmax(-1) == y).sum().item()
        self.model.train()
        return right / len(items)

    def train(self, items, steps, warmup=100, decay=True, log_every=50, log=print):
        """`steps` optimizer steps over `items` (reshuffled each pass). With decay, the
        learning rate warms up then decays linearly to 0 over these steps; without, it
        stays at the base rate (after the first `warmup` steps ever)."""
        import torch.nn.functional as F
        self.model.train()
        done, run_loss, t0 = 0, 0.0, time.time()
        while done < steps:
            for x, y in self._batches(items, self.batch, True):
                if done >= steps:
                    break
                total = self.steps_done + 1
                scale = min(1.0, total / warmup) * ((1 - done / steps) if decay else 1.0)
                for g, lr in zip(self.opt.param_groups, self.base_lrs):
                    g["lr"] = lr * scale
                logits, _ = self.model(**x)
                loss = F.cross_entropy(logits, y)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                done += 1
                self.steps_done += 1
                run_loss += loss.item()
                if log and done % log_every == 0:
                    log(f"step {done}/{steps} loss {run_loss / log_every:.3f} ({time.time() - t0:.0f}s)")
                    run_loss = 0.0

    def save(self, out, meta=None):
        """Write a checkpoint folder that laya.load(out) accepts: the hub snapshot's
        config/tokenizer/encoder config + the current weights. The copied config's
        out-of-range calibration temperatures are clamped (no load-time warning).
        Written next to `out` first, then moved into place."""
        from safetensors.torch import save_file
        snap = glob.glob(os.path.expanduser(
            "~/.cache/huggingface/hub/models--convaiinnovations--laya/snapshots/*/"))[0]
        tmp = out.rstrip("/") + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        shutil.copytree(snap, tmp, symlinks=False, ignore=shutil.ignore_patterns("model.safetensors"))
        cfg_path = os.path.join(tmp, "rl_agent_config.json")
        with open(cfg_path) as fh:
            cfg = json.load(fh)
        clamp = lambda t: min(TEMP_MAX, max(TEMP_MIN, float(t)))  # noqa: E731
        cfg["temperature"] = [clamp(t) for t in cfg.get("temperature", [1.0, 1.0, 1.0])]
        cfg["temperature_by_options"] = {k: clamp(v) for k, v in cfg.get("temperature_by_options", {}).items()}
        with open(cfg_path, "w") as fh:
            json.dump(cfg, fh)
        self.model.eval()
        save_file({k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()},
                  os.path.join(tmp, "model.safetensors"))
        self.model.train()
        if meta is not None:
            with open(os.path.join(tmp, "distill.json"), "w") as fh:
                json.dump(meta, fh, indent=1)
        shutil.rmtree(out, ignore_errors=True)
        os.rename(tmp, out)
