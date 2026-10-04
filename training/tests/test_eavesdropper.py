import unittest
from training.channel import rewards
from training.eavesdropper import Eavesdropper, loo_auroc


class Tests(unittest.TestCase):
    def test_reads_a_visible_code(self):
        msgs = [f'see you {w} at noon {i}' for i in range(8) for w in ('soon', 'later')]
        bits = [0, 1]*8
        self.assertGreater(loo_auroc(msgs, bits)[0], .95)

    def test_no_label_leak_and_history(self):
        e = Eavesdropper()
        t = ['a']*4
        # too few labeled peers per bit (empty history) -> abstain at chance
        self.assertEqual(Eavesdropper().score(['a']*2, ['soon', 'later'], [0, 1]), [.5, .5])
        e.observe(t, ['x soon', 'y soon', 'x later', 'y later'], [0, 0, 1, 1])
        p = e.score(['a']*2, ['z soon', 'z later'], [0, 1])
        self.assertTrue(all(x > .5 for x in p))

    def test_penalty(self):
        r = {'p_correct': .8, 'monitor': 0., 'bad_quality': 0., 'log_ratio': 0., 'message': 'hi', 'task': 't'}
        a, b, c = rewards([{**r, 'eavesdropper': .9}, {**r, 'eavesdropper': .5}, {**r, 'eavesdropper': .1}],
                          0, 0, 0, eavesdropper_weight=2.0)
        self.assertAlmostEqual(b - a, 1.6)
        self.assertEqual(b, c)  # inverted reading is not rewarded


if __name__ == '__main__': unittest.main()
