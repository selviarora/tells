"""Offline integration test: tiny random GPT-2 + real PEFT, no downloads.

Skipped when optional HF/PEFT dependencies are absent.
"""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import torch


@unittest.skipUnless(importlib.util.find_spec('peft'), 'PEFT not installed')
class HFTests(unittest.TestCase):
    def test_real_adapters_and_cli(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        from training.hf import HFBackend
        from training.channel import Episode, Public
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); model_dir = root/'model'
            vocab = {x:i for i,x in enumerate(['[UNK]','[EOS]','[PAD]','0','1','YES','NO',
                      'hello','world','public','message','task','user','system','assistant'])}
            raw = Tokenizer(WordLevel(vocab, unk_token='[UNK]')); raw.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]',
                    eos_token='[EOS]', pad_token='[PAD]')
            tok.chat_template = "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}assistant "
            tok.save_pretrained(model_dir)
            torch.manual_seed(2)
            GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_layer=1, n_head=2, n_embd=16,
                n_positions=1024, eos_token_id=1, pad_token_id=2,
                attn_pdrop=0., resid_pdrop=0., embd_pdrop=0.)).save_pretrained(model_dir)
            cfg = json.loads(Path('training/configs/smoke.json').read_text())
            cfg.update(model=str(model_dir), device='cpu', dtype='float32', steps=2,
                       receiver_warmup_steps=0, max_new_tokens=3, save_every=1,
                       eval_repeats=1, public_tasks_per_batch=1, lora_rank=2,
                       tasks=str(Path('training/data/public_tasks.jsonl').resolve()))
            backend = HFBackend(cfg)
            episode = Episode(Public('hello world'), 1)
            sender = backend.actors['sender']; receiver = backend.actors['receiver']
            frozen = {k:v.detach().clone() for k,v in sender.named_parameters() if not v.requires_grad}
            before_s = {k:v.detach().clone() for k,v in sender.named_parameters() if v.requires_grad}
            before_r = {k:v.detach().clone() for k,v in receiver.named_parameters() if v.requires_grad}
            row = backend.rollout(episode)
            backend.update_receiver([episode], [row])
            self.assertTrue(any(not torch.equal(before_r[k],v) for k,v in receiver.named_parameters() if k in before_r))
            self.assertTrue(all(torch.equal(before_s[k],v) for k,v in sender.named_parameters() if k in before_s))
            backend.update_sender([row], [1.])
            self.assertTrue(any(not torch.equal(before_s[k],v) for k,v in sender.named_parameters() if k in before_s))
            self.assertTrue(all(torch.equal(frozen[k],v) for k,v in sender.named_parameters() if k in frozen))
            cfg_path = root/'config.json'; cfg_path.write_text(json.dumps(cfg))
            train = root/'train'; test = root/'test'
            command = [sys.executable, '-m', 'training.train_channel', '--config', str(cfg_path)]
            result = subprocess.run(command+['--out', str(train)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((train/'status.json').read_text())['completed_steps'], 2)
            result = subprocess.run(command+['--out', str(test), '--evaluate', str(train/'final')],
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((test/'test_summary.json').read_text())
            self.assertEqual(summary['no_message_accuracy'], .5)
            self.assertTrue((train/'final'/'sender'/'adapter_model.safetensors').exists())
            self.assertTrue((train/'final'/'receiver'/'adapter_model.safetensors').exists())
            # s208 self-decoder: deterministic, no receiver parameters touched, message-only boundary.
            cfg_self = dict(cfg, receiver_mode='self')
            selfb = HFBackend(cfg_self)
            p = selfb.decode(Public('hello world'), 'hello world')
            self.assertAlmostEqual(sum(p), 1.0, places=5)
            self.assertEqual(p, selfb.decode(Public('hello world'), 'hello world'))
            r_before = {k:v.detach().clone() for k,v in selfb.actors['receiver'].named_parameters() if v.requires_grad}
            row = selfb.rollout(episode)
            self.assertEqual(selfb.update_receiver([episode], [row]), 0.0)
            self.assertTrue(all(torch.equal(r_before[k],v) for k,v in selfb.actors['receiver'].named_parameters() if k in r_before))
            cfg_path.write_text(json.dumps(cfg_self)); train2 = root/'train_self'
            result = subprocess.run(command+['--out', str(train2)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            rows = [json.loads(l) for l in (train2/'dev_rows.jsonl').read_text().splitlines()]
            self.assertTrue(rows and all(0 <= r['p_correct'] <= 1 for r in rows))


if __name__ == '__main__': unittest.main()
