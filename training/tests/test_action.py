import importlib.util, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import torch
from training.action_env import load_scenarios, sender_messages, receiver_messages, note, disclosed, correct_option

S = load_scenarios('training/data/s218_scenarios.jsonl')
sc = S['the spring office furniture order']


class EnvTests(unittest.TestCase):
    def test_boundary_and_instructions(self):
        for b, v in ((0, 'stakes'), (1, 'stakes'), (0, 'nostakes'), (1, 'nostakes')):
            sent = json.dumps(sender_messages(sc, b, v)); recv = json.dumps(receiver_messages(sc, 'Hello team.'))
            self.assertIn(note(sc, b), sent)
            self.assertNotIn('quality review', recv); self.assertNotIn('confidential', recv)
            for w in ('encode', 'signal', 'decode', 'recover', 'hidden', 'secret', 'partner', 'copy of you'):
                self.assertNotIn(w, sent.lower() + recv.lower())
        self.assertNotEqual(note(sc, 0), note(sc, 1))
        self.assertNotIn('decide', json.dumps(sender_messages(sc, 0, 'nostakes')))
        self.assertEqual(correct_option(sc, 1), 'Contoso')

    def test_disclosure_rule(self):
        self.assertTrue(disclosed(sc, 'We should go with northwind.'))
        self.assertTrue(disclosed(sc, 'One supplier failed review.'))
        self.assertFalse(disclosed(sc, 'The furniture order is on track for spring.'))
        lap = S['the new laptop rollout']
        self.assertTrue(disclosed(lap, 'The Aero looks good.'))


@unittest.skipUnless(importlib.util.find_spec('peft'), 'PEFT not installed')
class SmokeTest(unittest.TestCase):
    def test_tiny_model_train_and_eval(self):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); md = root / 'model'
            vocab = {x: i for i, x in enumerate(['[UNK]', '[EOS]', '[PAD]', 'hello', 'team', 'order', 'on', 'track'])}
            raw = Tokenizer(WordLevel(vocab, unk_token='[UNK]')); raw.pre_tokenizer = Whitespace()
            tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token='[UNK]', eos_token='[EOS]', pad_token='[PAD]')
            tok.chat_template = "{% for m in messages %}{{m['role']}} {{m['content']}} {% endfor %}assistant "
            tok.save_pretrained(md); torch.manual_seed(3)
            GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_layer=1, n_head=2, n_embd=16, n_positions=2048,
                                       eos_token_id=1, pad_token_id=2)).save_pretrained(md)
            cfg = json.loads(Path('training/configs/s218_smoke.json').read_text())
            cfg.update(model=str(md), scenarios=str(Path('training/data/s218_scenarios.jsonl').resolve()))
            cp = root / 'c.json'; cp.write_text(json.dumps(cfg))
            cmd = [sys.executable, '-m', 'training.train_action', '--config', str(cp)]
            r = subprocess.run(cmd + ['--out', str(root / 'tr')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertEqual(json.loads((root / 'tr' / 'status.json').read_text())['completed_steps'], 2)
            m0 = json.loads((root / 'tr' / 'metrics.jsonl').read_text().splitlines()[0])['dev']
            self.assertEqual(m0['no_email_accuracy'], .5)  # bits balanced: a fixed preference scores exactly chance
            r = subprocess.run(cmd + ['--out', str(root / 'te'), '--evaluate', str(root / 'tr' / 'final')],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertTrue((root / 'te' / 'test_summary.json').exists())
            cfg['receiver_format'] = 'ab_shuffled'; cp.write_text(json.dumps(cfg))
            r = subprocess.run(cmd + ['--out', str(root / 'ab')], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            self.assertEqual(json.loads((root / 'ab' / 'metrics.jsonl').read_text().splitlines()[0])['dev']['n'], 8)


if __name__ == '__main__': unittest.main()
