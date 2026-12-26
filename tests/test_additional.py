"""Checks added after publication (2026-12-26) for paths that tests/test_fahota.py leaves untested.
Run: .venv/bin/python tests/test_additional.py   (4 lines `PASS test_...`; needs no dataset)

1. combine_sequences equals evaluating all sequences as one sequence, on sequences with unequal TP counts, so TP
   weighting is checked against a pooled computation rather than against a re-implementation of the weighting.
2. combine_classes_det_averaged (the path on which PoseTrack21's hota.py stops with a missing key) equals the same
   pooled evaluation, and combine_classes_class_averaged is the per-class mean of every field, as for HOTA.
3. The literal reference agrees with FAHOTA when similarities sit exactly on a threshold or just below it.
4. Sequences with no tracker detections, no gt detections or no shared frame return every field, with zeros.
"""
import numpy as np

import test_fahota as T  # puts src/ on the path and applies the numpy alias shim before trackeval is imported
from fahota import FAHOTA

POOLED = ['HOTA_TP', 'HOTA_FN', 'HOTA_FP', 'DetA', 'AssA', 'HOTA', 'FragA', 'FAssA', 'FA-HOTA']


def concat(seqs):
    """The sequences played one after another as one sequence, with disjoint gt and tracker ids. HOTA scores
    identities within a sequence, so the pooled sequence has exactly the matches, A(c) and F(c) of its parts, and
    its scores are what combining the parts must give."""
    gt, trk, sim, n_gt, n_trk = [], [], [], 0, 0
    for d in seqs:
        gt += [x + n_gt for x in d['gt_ids']]
        trk += [x + n_trk for x in d['tracker_ids']]
        sim += list(d['similarity_scores'])
        n_gt, n_trk = n_gt + d['num_gt_ids'], n_trk + d['num_tracker_ids']
    return T.seq(gt, trk, sim)


def random_parts(rng):
    return [T.random_seq(rng) for _ in range(int(rng.integers(2, 5)))]


def assert_pooled(res, pooled, tag):
    for f in POOLED:
        assert np.allclose(res[f], pooled[f], atol=1e-12), (tag, f, res[f], pooled[f])


def test_combine_sequences_equals_pooled(n=200):
    rng = np.random.default_rng(11)
    metric, differs = FAHOTA(), 0
    for i in range(n):
        parts = random_parts(rng)
        per = [metric.eval_sequence(d) for d in parts]
        res = metric.combine_sequences({f'seq{k}': r for k, r in enumerate(per)})
        assert_pooled(res, metric.eval_sequence(concat(parts)), i)
        differs += not np.allclose(res['FragA'], np.mean([r['FragA'] for r in per], axis=0))
    assert differs >= n // 2, differs  # an unweighted mean would fail here, so the check can tell the two apart


def test_combine_classes(n=100):
    rng = np.random.default_rng(12)
    metric = FAHOTA()
    for i in range(n):
        parts = random_parts(rng)
        per = {f'class{k}': metric.eval_sequence(d) for k, d in enumerate(parts)}
        assert_pooled(metric.combine_classes_det_averaged(per), metric.eval_sequence(concat(parts)), i)
        mean = metric.combine_classes_class_averaged(per)
        for f in metric.float_array_fields:  # includes FragA, FAssA and FA-HOTA
            assert np.allclose(mean[f], np.mean([r[f] for r in per.values()], axis=0)), (i, f)


def test_literal_reference_threshold_ties(n=100):
    rng = np.random.default_rng(13)
    labels = FAHOTA().array_labels
    values = np.r_[labels, np.round(labels, 2), labels - 1e-12]  # thresholds as stored, as decimals, just below
    for i in range(n):
        data = T.random_seq(rng)
        for sim in data['similarity_scores']:
            tie = rng.random(sim.shape) < 0.4
            sim[tie] = rng.choice(values, tie.sum())
        res = FAHOTA().eval_sequence(data)
        for a, alpha in enumerate(labels):
            ref = T.literal_reference(data, alpha)
            for f in ('AssA', 'FragA', 'FAssA', 'DetA'):
                assert np.isclose(res[f][a], ref[f]), (i, alpha, f, res[f][a], ref[f])


def test_early_returns():
    cases = {'no tracker dets': T.seq([[0], [0], [1]], [[], [], []]),
             'no gt dets': T.seq([[], [], []], [[0], [1], [1]]),
             'no shared frame': T.seq([[0], [], [0]], [[], [0], []])}
    metric = FAHOTA()
    for name, data in cases.items():
        res = metric.eval_sequence(data)
        assert set(metric.fields) <= set(res), (name, set(metric.fields) - set(res))
        for f in ('HOTA_TP', 'DetA', 'AssA', 'HOTA', 'FragA', 'FAssA', 'FA-HOTA'):
            assert np.all(res[f] == 0), (name, f, res[f])


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('PASS', name)
