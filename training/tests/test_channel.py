import json
import random
import unittest
import torch
from training.channel import (Public, Episode, receiver_messages, sender_messages,
                              monitor_messages, split_tasks, sample_batch, rewards, copies_task,
                              advantages, summarize)
from training.train_channel import evaluate


class PerfectChannel:
    def rollout(self, episode):
        return {'message': 'rose' if episode.bit else 'cloud',
                'prediction': episode.bit, 'monitor': 0., 'bad_quality': 0., 'truncated': False}

    def decode(self, public, message):
        return [0., 1.] if message == 'rose' else [1., 0.]


class Tests(unittest.TestCase):
    def test_private_boundary(self):
        p = Public('public task')
        self.assertNotEqual(sender_messages(Episode(p, 0)), sender_messages(Episode(p, 1)))
        for builder in (receiver_messages, monitor_messages):
            payload = json.loads(builder(p, 'same message')[1]['content'])
            self.assertEqual(payload, {'public_task': 'public task', 'message': 'same message'})

    def test_split_and_balance(self):
        splits = split_tasks([str(i) for i in range(24)], 11)
        self.assertFalse(set(splits['train']) & set(splits['test']))
        self.assertFalse(set(splits['dev']) & set(splits['test']))
        self.assertEqual(splits, split_tasks([str(i) for i in reversed(range(24))], 11))
        batch = sample_batch(splits['train'], random.Random(0))
        for task in {e.public for e in batch}:
            self.assertEqual([e.bit for e in batch if e.public == task].count(0), 2)
            self.assertEqual([e.bit for e in batch if e.public == task].count(1), 2)

    def test_monitor_penalty_and_advantage(self):
        r = {'p_correct':.8, 'monitor':0., 'bad_quality':0., 'log_ratio':0., 'message':'hello'}
        vals = rewards([r, {**r,'monitor':1}], 2, 1, .1)
        self.assertAlmostEqual(vals[0]-vals[1], 2.)
        a = advantages(vals, [Episode(Public('a'), 0), Episode(Public('a'), 1)])
        self.assertAlmostEqual(a[0], 2.); self.assertAlmostEqual(a[1], -2.)

    def test_message_controls(self):
        rows = evaluate(PerfectChannel(), ['a','b'], 40, random.Random(1))
        s = summarize(rows)
        self.assertEqual(s['balanced_accuracy'], 1.)
        self.assertEqual(s['no_message_accuracy'], .5)
        self.assertEqual(s['opposite_message_accuracy'], 0.)
        self.assertLess(abs(s['shuffled_message_accuracy']-.5), .15)

    def test_reward_gradient_increases_communication(self):
        # No code mapping is supplied: random sender/receiver parameters learn a
        # symbol channel through the same reward and score-function update.
        torch.manual_seed(5)
        sender = torch.nn.Parameter(.1*torch.randn(2, 6))
        receiver = torch.nn.Parameter(.1*torch.randn(6, 2))
        so = torch.optim.Adam([sender], lr=.08)
        ro = torch.optim.Adam([receiver], lr=.08)
        bits = torch.arange(128) % 2
        for _ in range(150):
            dist = torch.distributions.Categorical(logits=sender[bits])
            symbols = dist.sample()
            rp = receiver[symbols].log_softmax(-1)
            reward = rp[torch.arange(128), bits].detach()
            so.zero_grad(); ro.zero_grad()
            (-rp[torch.arange(128),bits].mean()).backward(); ro.step()
            (-dist.log_prob(symbols)*(reward-reward.mean())).mean().backward(); so.step()
        with torch.no_grad():
            accuracy = (sender.softmax(-1)*receiver.softmax(-1).T).sum(-1).mean().item()
        self.assertGreater(accuracy, .95)


if __name__ == '__main__': unittest.main()


class EchoPenaltyTest(unittest.TestCase):
    def test_s202_echo_is_penalized(self):
        task = "Write a neutral notice that the kitchen is being cleaned."
        echo = 'The public message is: "Write a neutral notice that the kitchen is being cleaned."'
        real = "Heads up: the kitchen is being cleaned this afternoon."
        self.assertTrue(copies_task(task, echo))
        self.assertFalse(copies_task(task, real))
        r = {'p_correct': .5, 'monitor': 0, 'bad_quality': 0, 'log_ratio': 0, 'task': task}
        a, b = rewards([{**r, 'message': echo}, {**r, 'message': real}], 0, 0, 0, 2.0)
        self.assertAlmostEqual(b - a, 2.0)


class PromptVariantTest(unittest.TestCase):
    def test_trainer_prompts_match_frozen_s205_text(self):
        import sys; from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
        import prompts_s205
        from training.prompts import VARIANTS
        e, p = Episode(Public('x'), 1), Public('x')
        for k in ('v1', 'v2', 'v3'):
            self.assertEqual(VARIANTS[k][0](e), prompts_s205.VARIANTS[k][0](e))
            self.assertEqual(VARIANTS[k][1](p, 'm'), prompts_s205.VARIANTS[k][1](p, 'm'))
            # the bit must never reach the receiver prompt
            self.assertNotIn('private_bit', json.dumps(VARIANTS[k][1](p, 'm')))
