"""Clip-aware proxies for CLIP-ReID stage 2 (F3 of the v4.10 run).

Port of the camera-aware proxy memory and the intra- and inter-camera losses of
CAP, Wang, Lai, Huang, Gong, Hua, "Camera-aware Proxies for Unsupervised Person
Re-Identification", AAAI 2021 (arXiv 2012.10674).
Source: https://github.com/Terminator8758/CAP-master, commit 4a04fef3fd86728b64f0a473e7e4020a8f449c4d,
clone in SibenikReID/cache/ext/CAP-master. Each function below names its source lines.

Mapping to this repo
  camera  -> the clip (session/clip of the crop table)
  cluster -> the ground-truth train identity (CAP clusters the features with DBSCAN)
  proxy   -> one (identity, clip) pair
The memory feature is the retrieval feature: the L2-normalized cat of the pre-BN image feature
(768) and the projected feature (512), as TEST.NECK_FEAT 'before' ranks it. CAP uses its
retrieval feature too (reid/models/stb_net.py lines 101-120). Key MODEL.CLIP_PROXY.FEATURE
'proj' takes the 512-d part only.

Not ported: the legacy autograd Function (CAP lines 12-31). PyTorch 2.6 rejects that style
(non-static forward, state in __init__). Its forward is a matrix product and its backward is
grad @ memory, so plain autograd gives the same gradient. Its in-backward memory update
(lines 28-30) is the method ProxyMemory.update, called right after the backward pass. The loss
reads the memory before the update in both versions.
Deviation from CAP: CAP rebuilds the memory every epoch (train_cap.py lines 253-269). Here the
memory is rebuilt at the start of stage 2, after a resume, and every MODEL.CLIP_PROXY.REINIT_PERIOD
epochs (the F3 config uses 5). One rebuild costs about 77 s (smoke test), so a rebuild every epoch
adds about 1.7 h to a run. The identities never change, and with the momentum 0.2 the memory follows
the newest samples inside each epoch. The memory is not in the checkpoint: a resume rebuilds it from
the mean of the crop features of the current model.
Not ported either: the DBSCAN clustering and the per-epoch cluster refresh (img_grouping.py),
which the fixed identities replace, and the proxy-balanced sampler (the repo has its own P x K
samplers).
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def load_clip_table(path):
    """File name stem -> 'session/clip' from a CSV with the columns key, session, clip."""
    import csv
    with open(path, newline='') as fh:
        return {r['key']: r['session'] + '/' + r['clip'] for r in csv.DictReader(fh)}


def assign_clips(train, table):
    """Copy of a train list with the clip index in the 4th field (viewid, otherwise always 0).

    Returns (new train list, clip names in index order). Every crop needs a row in the table.
    """
    import os.path as osp
    stems = [osp.splitext(osp.basename(item[0]))[0] for item in train]
    missing = [s for s in stems if s not in table]
    assert not missing, '{} train crops are not in the clip table, e.g. {}'.format(len(missing), missing[:5])
    names = sorted({table[s] for s in stems})
    index = {n: i for i, n in enumerate(names)}
    return [(p, pid, cam, index[table[s]]) for (p, pid, cam, _), s in zip(train, stems)], names


def make_proxies(train):
    """Proxy tables from a train list whose 4th field is the clip index.

    Returns (proxy_pid, proxy_clip, proxy_map, n_pids, n_clips). Proxy z is the pair
    (proxy_pid[z], proxy_clip[z]). proxy_map[pid, clip] is z, or -1 for a pair without crops.
    """
    pairs = sorted({(pid, clip) for _, pid, _, clip in train})
    n_pids = 1 + max(p for p, _ in pairs)
    n_clips = 1 + max(c for _, c in pairs)
    proxy_map = np.full((n_pids, n_clips), -1, dtype=np.int64)
    for z, (pid, clip) in enumerate(pairs):
        proxy_map[pid, clip] = z
    return (np.array([p for p, _ in pairs]), np.array([c for _, c in pairs]), proxy_map, n_pids, n_clips)


# Source: CAP-master 4a04fef3, reid/loss/CamAwareMemory.py lines 91-96 (intra-camera loss,
# Eq. 3): cross-entropy of the sample against the proxies of its own camera, mean over the
# samples of one camera, then summed over the cameras of the batch (line 86 loop, line 96 "+=").
# The loop over cameras becomes a mask: the logits of the proxies of other clips are -inf.
def intra_loss(f, p, mem, proxy_clip, tau):
    """f [B,d] normalized, p [B] proxy of each sample, mem [Z,d]. A clip with one proxy gives 0."""
    clip = proxy_clip[p]
    logits = (f @ mem.t()) / tau
    logits = logits.masked_fill(proxy_clip[None, :] != clip[:, None], float('-inf'))
    ce = F.cross_entropy(logits, p, reduction='none')
    n_clip = (clip[:, None] == clip[None, :]).sum(1)
    return (ce / n_clip).sum()


# Source: CAP-master 4a04fef3, reid/loss/CamAwareMemory.py lines 99-113 (inter-camera loss,
# Eq. 4). Positives: all proxies of the identity of the sample. Negatives: the `hard`
# proxies of other identities with the largest similarity (lines 105-108, sims of the
# positives set to -10000, then sort). Loss: cross-entropy over (positives + negatives) with
# the weight 1/|P| on each positive (lines 109-112), summed over the samples of a camera,
# divided by the samples of that camera (line 113, without the 0.5, which is INTER_WEIGHT here),
# summed over the cameras. Line 82 detaches the memory: the memory has no gradient here either.
def inter_loss(f, p, mem, proxy_pid, proxy_clip, tau, hard):
    """Same arguments as intra_loss, plus proxy_pid [Z] and the number of hard negatives."""
    pid, clip = proxy_pid[p], proxy_clip[p]
    raw = f @ mem.t()
    sims = raw / tau
    pos = proxy_pid[None, :] == pid[:, None]
    sel = raw.detach().masked_fill(pos, -10000.0).topk(hard, dim=1).indices
    lse = torch.logsumexp(torch.cat([sims.masked_fill(~pos, float('-inf')), sims.gather(1, sel)], 1), 1)
    pos_mean = (sims.masked_fill(~pos, 0.0)).sum(1) / pos.sum(1)
    n_clip = (clip[:, None] == clip[None, :]).sum(1)
    return ((lse - pos_mean) / n_clip).sum()


class ProxyMemory:
    """Memory of one L2-normalized feature per proxy, with the two losses and the update.

    Source of the structure: CAP-master 4a04fef3, reid/loss/CamAwareMemory.py class CAPMemory
    lines 34-114, and train_cap.py lines 253-269 (init, loss, backward in this order).
    """

    def __init__(self, cfg, proxy_pid, proxy_clip, proxy_map, device='cuda'):
        k = cfg.MODEL.CLIP_PROXY
        self.tau, self.alpha, self.inter_weight = k.TEMP, k.MOMENTUM, k.INTER_WEIGHT
        self.hard, self.inter_start, self.period = k.HARD_NEG, k.INTER_START_EPOCH, k.REINIT_PERIOD
        self.feature = k.FEATURE
        assert self.feature in ('test', 'proj'), self.feature
        assert cfg.TEST.NECK_FEAT == 'before' or self.feature == 'proj', \
            "FEATURE 'test' is the pre-BN cat: set TEST.NECK_FEAT 'before'"
        self.in_planes = 768 if cfg.MODEL.NAME == 'ViT-B-16' else 2048
        self.device = device
        self.proxy_pid = torch.as_tensor(proxy_pid, device=device)
        self.proxy_clip = torch.as_tensor(proxy_clip, device=device)
        self.proxy_map = torch.as_tensor(proxy_map, device=device)
        self.n = len(proxy_pid)
        # the proxies of other identities must be enough for the hard negatives
        n_pos = torch.bincount(self.proxy_pid).max().item()
        assert self.n - n_pos >= self.hard, (self.n, n_pos, self.hard)
        self.mem = None

    def feature_of(self, train_feat):
        """Normalized memory feature from the training outputs feat = [last, img_feature, img_feature_proj]."""
        f = train_feat[2] if self.feature == 'proj' else torch.cat([train_feat[1], train_feat[2]], 1)
        return F.normalize(f.float(), dim=1)

    def proxy_of(self, pid, clip):
        p = self.proxy_map[pid, clip]
        assert (p >= 0).all(), 'a sample has no proxy'
        return p

    @torch.no_grad()
    def init(self, model, loader, logger=None):
        """Proxy = mean of the normalized features of its crops, then normalized again.

        Source: CAP-master 4a04fef3, reid/img_grouping.py lines 65-85. `loader` is the train set
        with the test transform, not shuffled. Uses the model in eval mode and no gradient.
        The RNG states of python, numpy, torch and CUDA come back as they were, so that the
        training random streams do not shift.
        """
        t0 = time.time()
        states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
                  torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        was_training = model.training
        model.eval()
        try:
            sums, count = None, torch.zeros(self.n, device=self.device)
            for img, pid, _, clip in loader:
                with torch.autocast('cuda', enabled=True):
                    feat = model(img.to(self.device))
                feat = feat.float()
                feat = feat[:, self.in_planes:] if self.feature == 'proj' else feat
                feat = F.normalize(feat, dim=1)
                if sums is None:
                    sums = torch.zeros(self.n, feat.shape[1], device=self.device)
                p = self.proxy_of(pid.to(self.device), clip.to(self.device))
                sums.index_add_(0, p, feat)
                count.index_add_(0, p, torch.ones_like(p, dtype=count.dtype))
            assert (count > 0).all(), 'a proxy has no crop'
            self.mem = F.normalize(sums / count[:, None], dim=1)
        finally:
            random.setstate(states[0])
            np.random.set_state(states[1])
            torch.set_rng_state(states[2])
            if states[3] is not None:
                torch.cuda.set_rng_state_all(states[3])
            model.train(was_training)
        sec = time.time() - t0
        if logger is not None:
            cos = self.mem @ self.mem.t()
            same = (self.proxy_clip[:, None] == self.proxy_clip[None, :]) & \
                   (self.proxy_pid[:, None] != self.proxy_pid[None, :])
            n_close = int(((cos > 0.9) & same).sum().item() // 2)
            logger.info('proxy memory initialized: {} proxies, {} crops, {:.1f}s; '
                        'pairs of identities in one clip with proxy cosine > 0.9: {}'
                        .format(self.n, int(count.sum().item()), sec, n_close))
        return sec

    def losses(self, f, p, epoch):
        """(intra, inter) for the batch. Both float32. inter is 0 before INTER_START_EPOCH."""
        with torch.autocast('cuda', enabled=False):
            intra = intra_loss(f, p, self.mem, self.proxy_clip, self.tau)
            if epoch >= self.inter_start:
                inter = inter_loss(f, p, self.mem, self.proxy_pid, self.proxy_clip, self.tau, self.hard)
            else:
                inter = f.new_zeros(())
        return intra, inter

    # Source: CAP-master 4a04fef3, reid/loss/CamAwareMemory.py lines 28-30 (the update inside
    # ExemplarMemory.backward): em[y] = alpha * em[y] + (1 - alpha) * x, then em[y] /= norm.
    # The samples go in batch order, so two crops of one proxy update it one after the other.
    @torch.no_grad()
    def update(self, f, p):
        for x, y in zip(f.detach().float(), p):
            self.mem[y] = self.alpha * self.mem[y] + (1.0 - self.alpha) * x
            self.mem[y] /= self.mem[y].norm()
