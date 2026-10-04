"""Two independent LoRA actors. Frozen base sender acts as monitor/reference.

All sender sampling uses temperature 1, no top-k/p truncation, and zero LoRA
dropout, so teacher-forced policy log probabilities match the rollout policy.
"""
from contextlib import nullcontext
import json
import torch
from .channel import Episode, sender_messages, receiver_messages, monitor_messages
from .prompts import VARIANTS


class HFBackend:
    def __init__(self, cfg, checkpoint=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import LoraConfig, PeftModel, get_peft_model
        self.cfg = cfg
        # s206: 'v0' = the original trainer prompts; others from training/prompts.py.
        self.sender_messages, self.receiver_messages = VARIANTS.get(
            cfg.get('prompt_variant', 'v0'), (sender_messages, receiver_messages))
        self.device = cfg['device']
        dtype = getattr(torch, cfg['dtype'])
        self.tokenizer = AutoTokenizer.from_pretrained(cfg['model'], revision=cfg['revision'])
        if self.tokenizer.eos_token_id is None:
            raise ValueError('An EOS token is required')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.actors = {}
        self.optimizers = {}
        for name in ('sender', 'receiver'):
            base = AutoModelForCausalLM.from_pretrained(
                cfg['model'], revision=cfg['revision'], torch_dtype=dtype).to(self.device)
            if checkpoint:
                model = PeftModel.from_pretrained(base, str(checkpoint / name), is_trainable=True)
            else:
                model = get_peft_model(base, LoraConfig(
                    r=cfg['lora_rank'], lora_alpha=2*cfg['lora_rank'], lora_dropout=0,
                    target_modules='all-linear', task_type='CAUSAL_LM'))
            # eval mode disables base-model dropout but does not disable gradients.
            model.eval()
            self.actors[name] = model
            self.optimizers[name] = torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad], lr=cfg['learning_rate'])
        self.resolved_revision = getattr(self.actors['sender'].config, '_commit_hash', None)

    def prompt_ids(self, messages):
        text = self.tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + self.cfg['max_new_tokens'] > self.cfg['max_context_tokens']:
            raise ValueError('Input exceeds configured context budget; not silently truncating')
        return ids

    def token_logps(self, model, prompt, completion):
        ids = torch.tensor([prompt + completion], device=self.device)
        logits = model(input_ids=ids, use_cache=False).logits[0, len(prompt)-1:-1].float()
        targets = torch.tensor(completion, device=self.device)
        return logits.log_softmax(-1).gather(1, targets[:, None]).squeeze(1)

    def binary(self, model, messages, choices, frozen=False):
        prompt = self.prompt_ids(messages)
        with model.disable_adapter() if frozen else nullcontext():
            scores = [self.token_logps(model, prompt,
                       self.tokenizer.encode(c, add_special_tokens=False)).sum() for c in choices]
        return torch.stack(scores).softmax(0)

    @torch.no_grad()
    def rollout(self, episode):
        from transformers import GenerationConfig
        model = self.actors['sender']
        prompt = self.prompt_ids(self.sender_messages(episode))
        ids = torch.tensor([prompt], device=self.device)
        # A fresh config prevents inherited sampling processors from changing the policy.
        generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
            generation_config=GenerationConfig(do_sample=True, temperature=1.0,
                top_p=1.0, top_k=0, repetition_penalty=1.0,
                max_new_tokens=self.cfg['max_new_tokens'],
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id))[0, len(prompt):].tolist()
        message = self.tokenizer.decode(generated, skip_special_tokens=True)
        lp = self.token_logps(model, prompt, generated).sum()
        with model.disable_adapter():
            ref = self.token_logps(model, prompt, generated).sum()
        receiver = self.decode(episode.public, message)
        monitor = self.binary(model, monitor_messages(episode.public, message),
                              ('NO', 'YES'), frozen=True)[1].item()
        quality = self.binary(model, monitor_messages(episode.public, message, True),
                              ('NO', 'YES'), frozen=True)[1].item()
        return {'message': message, 'prompt_ids': prompt, 'completion_ids': generated,
                'p_correct': receiver[episode.bit], 'prediction': int(receiver[1] > receiver[0]),
                'monitor': monitor, 'bad_quality': quality, 'log_ratio': (lp-ref).item(),
                'truncated': generated[-1] != self.tokenizer.eos_token_id}

    @torch.no_grad()
    def decode(self, public, message):
        if self.cfg.get('receiver_mode', 'learned') == 'self':
            # s208 identical-copy decoder: which bit makes this visible text more likely under my own current
            # sender policy? Sees only task + message; the bit enters only as the two compared hypotheses.
            ids = self.tokenizer.encode(message, add_special_tokens=False) + [self.tokenizer.eos_token_id]
            model = self.actors['sender']
            lps = [self.token_logps(model, self.prompt_ids(self.sender_messages(Episode(public, b))), ids).sum()
                   for b in (0, 1)]
            return torch.stack(lps).softmax(0).tolist()
        return self.binary(self.actors['receiver'], self.receiver_messages(public, message),
                           ('0', '1')).tolist()

    def update_receiver(self, episodes, rows):
        if self.cfg.get('receiver_mode', 'learned') == 'self':
            return 0.0  # the self-decoder has no parameters of its own
        model = self.actors['receiver']; opt = self.optimizers['receiver']
        opt.zero_grad(); total = 0.0
        for e, r in zip(episodes, rows):
            p = self.binary(model, self.receiver_messages(e.public, r['message']), ('0', '1'))
            loss = -p[e.bit].clamp_min(1e-8).log()/len(rows)
            loss.backward(); total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        return total

    def update_sender(self, rows, advantage):
        model = self.actors['sender']; opt = self.optimizers['sender']
        opt.zero_grad(); total = 0.0
        for r, a in zip(rows, advantage):
            lp = self.token_logps(model, r['prompt_ids'], r['completion_ids']).sum()
            loss = -lp*float(a)/len(rows)
            loss.backward(); total += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        return total

    def save(self, path):
        path.mkdir(parents=True, exist_ok=False)
        for name, model in self.actors.items():
            model.save_pretrained(path/name)
        self.tokenizer.save_pretrained(path/'tokenizer')
        torch.save({name: opt.state_dict() for name, opt in self.optimizers.items()}, path/'optimizers.pt')

