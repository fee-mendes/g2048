"""Fine-tune Laya on (board, move[, sign]) examples, with the runner's exact prompt.

The `laya` package has no training API, so this trains its PyTorch model directly
over the four option markers (U, D, L, R): positive examples ("play this move here")
with cross-entropy, negative ones ("avoid this move here") with an unlikelihood term,
-log(1 - p(move)). AdamW, encoder at `lr` and decision head at 10x. `top_layers`
trains only the top encoder layers + the head (much less GPU memory for gradients
and optimizer state). Used by scripts/distill.py (offline) and loop/laya_live.py
(live, in-process, from the positions table).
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
    def __init__(self, model=HUB_ID, device=None, lr=2e-5, batch=32, seed=0, agent=None, top_layers=None):
        """Loads `model`, or trains an already loaded `agent` in place (the live decider's)."""
        import torch
        torch.manual_seed(seed)
        self.torch = torch
        if agent is None:
            import laya
            agent = laya.load(model, device=device)
        self.agent = agent
        self.model, self.device = self.agent.model, self.agent.device
        self.batch = batch
        enc = self.model.encoder
        if top_layers:
            for p in enc.parameters():
                p.requires_grad_(False)
            for m in list(enc.layers[-top_layers:]) + [enc.final_norm]:
                for p in m.parameters():
                    p.requires_grad_(True)
        enc_params = [p for p in enc.parameters() if p.requires_grad]
        head_params = [p for n, p in self.model.named_parameters() if not n.startswith("encoder.")]
        self.opt = torch.optim.AdamW([
            {"params": enc_params, "lr": lr},
            {"params": head_params, "lr": lr * 10},
        ], weight_decay=0.01)
        self.base_lrs = [g["lr"] for g in self.opt.param_groups]
        self.steps_done = 0

    def encode(self, rows):
        """(board exponents in canonical orientation, move char[, sign]) -> tokenized items.
        sign +1 (default): prefer this move; -1: avoid it."""
        ids = ["move"]
        internal = {"move": self.agent._to_internal(QUESTIONS["move"])}
        order = list(QUESTIONS["move"]["criteria"])  # marker order: U, D, L, R
        out = []
        for row in rows:
            board, move = row[0], row[1]
            item = self.agent._encode_state(laya_state(board), ids, internal)[0]
            item["label"] = order.index(move)
            item["sign"] = row[2] if len(row) > 2 else 1
            out.append(item)
        return out

    def _batches(self, items, bs, shuffle):
        idx = list(range(len(items)))
        if shuffle:
            random.shuffle(idx)
        for s in range(0, len(idx), bs):
            chunk = [items[i] for i in idx[s:s + bs]]
            yield self._collate(chunk)

    def _collate(self, chunk):
        from laya.common import collate_items
        b = collate_items([[it] for it in chunk], self.agent.tok.pad_token_id)
        keys = ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")
        signs = self.torch.tensor([it.get("sign", 1) for it in chunk], dtype=self.torch.float32)
        return {k: b[k].to(self.device) for k in keys}, b["label"].to(self.device), signs.to(self.device)

    def _loss(self, logits, y, signs):
        """Cross-entropy on positive examples, unlikelihood -log(1 - p) on negative ones."""
        logp = self.torch.log_softmax(logits, -1).gather(1, y[:, None]).squeeze(1)
        pos = -logp
        neg = -self.torch.log1p(-logp.exp().clamp(max=1 - 1e-6))
        return self.torch.where(signs > 0, pos, neg).mean()

    def accuracy(self, items):
        """Share of positive items where Laya's top option is the label."""
        pos, _ = self.rates(items)
        return pos

    def rates(self, items):
        """(share of positive items where Laya's top option is the move,
            share of negative items where it is not), None where there are no such items."""
        if not items:
            return None, None
        self.model.eval()
        hit = {1: 0, -1: 0}
        n = {1: 0, -1: 0}
        with self.torch.no_grad():
            for x, y, signs in self._batches(items, 64, False):
                logits, _ = self.model(**x)
                top = logits.argmax(-1) == y
                for t, sg in zip(top.tolist(), signs.tolist()):
                    k = 1 if sg > 0 else -1
                    n[k] += 1
                    hit[k] += t if k == 1 else (not t)
        return (hit[1] / n[1] if n[1] else None), (hit[-1] / n[-1] if n[-1] else None)

    def step(self, items, warmup=50):
        """One optimizer step on a random batch from `items`; leaves the model in eval mode
        (so a live decider sharing the model keeps inferring without dropout). Returns the loss."""
        chunk = random.sample(items, min(self.batch, len(items)))
        x, y, signs = self._collate(chunk)
        self.model.train()
        scale = min(1.0, (self.steps_done + 1) / warmup)
        for g, lr in zip(self.opt.param_groups, self.base_lrs):
            g["lr"] = lr * scale
        logits, _ = self.model(**x)
        loss = self._loss(logits, y, signs)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
        self.opt.step()
        self.model.eval()
        self.steps_done += 1
        return loss.item()

    def train(self, items, steps, warmup=100, decay=True, log_every=50, log=print):
        """`steps` optimizer steps over `items` (reshuffled each pass). With decay, the
        learning rate warms up then decays linearly to 0 over these steps; without, it
        stays at the base rate (after the first `warmup` steps ever)."""
        self.model.train()
        done, run_loss, t0 = 0, 0.0, time.time()
        while done < steps:
            for x, y, signs in self._batches(items, self.batch, True):
                if done >= steps:
                    break
                total = self.steps_done + 1
                scale = min(1.0, total / warmup) * ((1 - done / steps) if decay else 1.0)
                for g, lr in zip(self.opt.param_groups, self.base_lrs):
                    g["lr"] = lr * scale
                logits, _ = self.model(**x)
                loss = self._loss(logits, y, signs)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self.torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], 1.0)
                self.opt.step()
                done += 1
                self.steps_done += 1
                run_loss += loss.item()
                if log and done % log_every == 0:
                    log(f"step {done}/{steps} loss {run_loss / log_every:.3f} ({time.time() - t0:.0f}s)")
                    run_loss = 0.0

    def save(self, out, meta=None, half=True):
        """Write a checkpoint folder that laya.load(out) accepts: the hub snapshot's
        config/tokenizer/encoder config + the current weights, in fp16 by default
        (~800 MB instead of 1.6 GB, same play: laya.load converts them back). The
        copied config's out-of-range calibration temperatures are clamped (no load-time
        warning). Written next to `out` first, then moved into place."""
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
        weights = {k: v.detach().cpu().contiguous() for k, v in self.model.state_dict().items()}
        if half:
            weights = {k: (v.half() if v.is_floating_point() else v) for k, v in weights.items()}
        save_file(weights, os.path.join(tmp, "model.safetensors"))
        self.model.train()
        if meta is not None:
            with open(os.path.join(tmp, "distill.json"), "w") as fh:
                json.dump(meta, fh, indent=1)
        shutil.rmtree(out, ignore_errors=True)
        os.rename(tmp, out)
