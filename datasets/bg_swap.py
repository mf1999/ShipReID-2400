"""F1 of the v4.10 run: background swap of the training crops (INPUT.BG_SWAP.*, default off).

With probability PROB the vessel of a crop (SAM 2 mask) goes onto a new background, before
T.Resize. The idea is online background replacement of Tian et al., CVPR 2018, "Eliminating
Background-bias for Robust Person Re-identification", Section 3.3 and Eq. 1:
I_out = I_in * M + R * (1 - M), p = 0.5. That paper has no published code, so this file is our
own implementation. Sources of the parts:

* The composite, the feather and the fill of never-seen plate pixels are the rules of
  SibenikReID/scripts/shortcut_arms.py (alpha_of, composite, plate_region; the evaluation arms
  MS, MR and X use them). alpha_of and composite are copied in this file, so that the submodule
  does not import from the parent repo. fix410_bgswap_check.py checks that the copies give the
  same pixels as shortcut_arms.
* Kind "tile": the ONLY-BG-T construction of Xiao et al., ICLR 2021 (arXiv 2006.09994),
  Appendix A: the largest rectangular strip (horizontal or vertical) outside the bounding box is
  tiled over the whole image. The repo MadryLab/backgrounds_challenge has no code for it.
* Kind "adv": the worst-case rule of MadryLab/backgrounds_challenge, commit 46d224bb,
  tools/model_utils.py::adv_bgs_eval_model (lines 118-162; line 142 composes
  inp * (1 - mask) + mask * bg, lines 159-161 take a foreground as vulnerable when any
  background changes the prediction). We mine the table offline at each checkpoint
  (SibenikReID/scripts/fix410_f1hook.py) instead of the full search for each sample.

Kinds (weights KIND_WEIGHTS):
  plate        real plate of another TRAIN clip at the box of the crop, no change
  plate_photo  the same plate with random gamma, white balance, haze, sea color, contrast
  gauss        sample of N(mean, std^2) of the donor plate, for each pixel
  tile         ONLY-BG-T strip tiled over the box (or 16 x 16 patches of the plate, shuffled)
  hist         i.i.d. pixels of the 16^3-bin color histogram of the plate region, blurred
  adv          the background of the mined table for the identity (plate_photo while no table)
The vessel is flipped (FG_FLIP_PROB) and its light changes (FG_LIGHT_PROB) independent of the
background.

Default off. With PROB <= 0 the transform returns the image before it calls any random
generator, and make_dataloader does not even create it. Random numbers in the workers come
from a numpy Generator seeded with torch.initial_seed() of the worker, per process.

v4.11 run: prob_for_epoch() gives the probability of a swap-probability curriculum (INPUT.BG_SWAP.PROB_SCHEDULE).
swap_forced() swaps with probability 1 for view 2 of the consistency loss (MODEL.BG_CONSIST, datasets/two_view.py).
With the schedule off and BG_CONSIST.WEIGHT 0, the code path and the random numbers are those of v4.10.

Statistics: each sample appends one line to <stats dir>/<base seed>_<worker>.log (a new set of
workers for each epoch). aggregate_stats() sums these lines to one JSON line for each epoch.
"""
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FEATHER_SIGMA = 1.0
CIRC_KINDS = ("plate", "plate_photo")
TILE_MIN = 8
JPEG_QUALITY = 95   # shortcut_common.JPEG_QUALITY


# ── the evaluation rules of shortcut_arms.py (copied) ────────────────────────
def alpha_of(mask, sigma=FEATHER_SIGMA):
    """Feathered alpha in [0, 1] (H x W x 1) of a 0/255 mask. shortcut_arms.alpha_of."""
    a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), sigma)
    return np.clip(a, 0, 1)[..., None]


def composite(fg, bg, alpha):
    """shortcut_arms.composite: alpha * fg + (1 - alpha) * bg, rounded to uint8."""
    return np.clip(alpha * fg.astype(np.float32) + (1 - alpha) * bg.astype(np.float32) + 0.5, 0, 255).astype(np.uint8)


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "1.0")


class BgSwap:
    """Callable (PIL image, image path) -> PIL image. Installed as ImageDataset.pre_transform."""

    def __init__(self, cfg, adv_dir=None, stats=True):
        c = cfg.INPUT.BG_SWAP
        self.c = c
        self.last_flip = False   # F2 (datasets/cf_data.py) reads it: did the last call flip the vessel?
        self.prob = float(c.PROB)
        self.kinds = list(c.KINDS)
        w = np.asarray(c.KIND_WEIGHTS, dtype=np.float64)
        assert len(w) == len(self.kinds) and (w >= 0).all() and w.sum() > 0
        self.weights = w / w.sum()
        self.stats_dir = (Path(c.STATS_DIR) if c.STATS_DIR else (Path(cfg.OUTPUT_DIR) / 'bg_swap_stats')) if stats else None
        self.adv_dir = Path(adv_dir or c.ADV_DIR or (Path(cfg.OUTPUT_DIR) / 'bg_adv'))
        if self.prob <= 0 and cfg.MODEL.BG_CONSIST.WEIGHT <= 0:
            return  # inert: nothing else is loaded
        # Static circularity guard: the weight of the kinds that can be the exact evaluation recipe.
        self.plate_share = float(self.weights[self.kinds.index('plate')]) if 'plate' in self.kinds else 0.0
        assert self.plate_share <= c.MAX_EXACT_SHARE + 1e-9, \
            'kind weight of plate {:.3f} > MAX_EXACT_SHARE {}'.format(self.plate_share, c.MAX_EXACT_SHARE)
        self.meta = {}
        with open(c.CROP_META, newline='') as fh:
            for r in csv.DictReader(fh):
                self.meta[r['key']] = (r['session'] + '__' + r['clip'], r['session'], int(r['pid']),
                                       int(r['x1']), int(r['y1']), int(r['x2']), int(r['y2']),
                                       int(r['crop_w']), int(r['crop_h']))
        self.masks_dir = Path(c.MASKS_DIR)
        self.mask_ok = None
        if c.MASK_GATE:
            with open(c.MASK_GATE, newline='') as fh:
                self.mask_ok = {r['key'] for r in csv.DictReader(fh) if _truthy(r['mask_ok'])}
        doc = json.loads((Path(c.PLATES_NPY_DIR) / 'donors.json').read_text())
        assert doc['complete'] or c.ALLOW_PARTIAL, \
            '{} donor clips are still pending (run fix410_f1_plates_npy.py)'.format(doc['n_pending'])
        self.plates_dir = Path(c.PLATES_NPY_DIR)
        self.donors = sorted(doc['clips'])
        self.donor_session = {d: doc['clips'][d]['session'] for d in self.donors}
        self.donor_hole = {d: doc['clips'][d]['hole'] for d in self.donors}
        assert self.donors
        self.by_session = {}
        for d in self.donors:
            self.by_session.setdefault(self.donor_session[d], []).append(d)
        self.sessions = sorted(self.by_session)
        self._pid = None  # process that owns the lazy state
        self._maps = {}

    def reset_if_fresh(self, output_dir):
        """At a fresh stage-2 start (no stage-2 checkpoint in output_dir) delete the adv tables and the
        worker logs of an older run, so that this run does not read a stale table. Call once, in the
        main process (make_dataloader)."""
        import shutil
        if any(Path(output_dir).glob('ViT-B-16_[0-9]*.pth')):
            return
        if self.adv_dir.is_dir():
            shutil.rmtree(self.adv_dir)
        if self.stats_dir and self.stats_dir.is_dir():
            for f in self.stats_dir.glob('*.log'):
                f.unlink()

    # ── lazy state, rebuilt in every worker process ──────────────────────────
    def _ensure_proc(self):
        if self._pid == os.getpid():
            return
        self._pid = os.getpid()
        self._maps = {}
        cv2.setNumThreads(1)
        import torch
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        self._base = torch.initial_seed() - wid
        self.rng = np.random.default_rng([int(torch.initial_seed()) % (2 ** 63), wid])
        self.adv = self._load_adv()
        self._log_fd = None
        if self.stats_dir:
            self.stats_dir.mkdir(parents=True, exist_ok=True)
            self._log_fd = os.open(str(self.stats_dir / '{}_{}.log'.format(self._base, wid)),
                                   os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)

    def _load_adv(self):
        """{pid: [(kind, donor, seed), ...]} of the newest table (by name ep<NNN>.csv), or {}."""
        files = sorted(self.adv_dir.glob('ep*.csv')) if self.adv_dir.is_dir() else []
        if not files:
            return {}
        adv = {}
        with open(files[-1], newline='') as fh:
            for r in csv.DictReader(fh):
                if r['donor'] in self.donor_session:   # a row of an older donor set is skipped
                    adv.setdefault(int(r['pid']), []).append((r['kind'], r['donor'], int(r['seed'])))
        return adv

    def _arr(self, donor, what):
        k = (donor, what)
        a = self._maps.get(k)
        if a is None:
            a = self._maps[k] = np.load(self.plates_dir / '{}_{}.npy'.format(donor, what), mmap_mode='r')
        return a

    def _region(self, donor, what, box):
        x1, y1, x2, y2 = box
        return np.array(self._arr(donor, what)[y1:y2, x1:x2])

    def _donor_ok(self, donor, box):
        """The donor rule of shortcut_arms: at most MAX_UNSEEN never-seen plate pixels at the box."""
        x1, y1, x2, y2 = box
        a = self._arr(donor, 'plate')
        if x2 > a.shape[1] or y2 > a.shape[0]:
            return False
        if not self.donor_hole[donor]:
            return True
        return float(np.mean(self._arr(donor, 'hole')[y1:y2, x1:x2])) <= self.c.MAX_UNSEEN

    def pick_donor(self, rng, own_clip, box):
        """Donor session first (uniform over the sessions with donor clips), then a clip of it (uniform),
        then the own-clip rule and the unseen rule. The cross-session condition is the measured failure,
        and one session holds most of the donor clips, so a uniform choice over clips would hide it."""
        for _ in range(20):
            sess = self.sessions[int(rng.integers(len(self.sessions)))]
            cl = self.by_session[sess]
            d = cl[int(rng.integers(len(cl)))]
            if d != own_clip and self._donor_ok(d, box):
                return d
        return None

    def read_mask(self, key, size):
        """The 0/255 mask of a crop, or None when the crop has no valid mask."""
        if self.mask_ok is not None and key not in self.mask_ok:
            return None
        m = cv2.imread(str(self.masks_dir / (key + '.png')), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != (size[1], size[0]):
            return None
        return m

    # ── backgrounds ──────────────────────────────────────────────────────────
    def _photo(self, bg, rng):
        """Photometric changes of the plate, each with p PHOTO_PROB. Returns (bg float32, n changes)."""
        c, p = self.c, self.c.PHOTO_PROB
        x = bg.astype(np.float32)
        n = 0
        if rng.random() < p:
            g = rng.uniform(*c.GAMMA)
            x = 255.0 * (x / 255.0) ** g
            n += 1
        if rng.random() < p:
            x = x * np.array([1.0, rng.uniform(*c.WB_G), rng.uniform(*c.WB_R)], np.float32)  # BGR
            n += 1
        if rng.random() < p:
            a, gray = rng.uniform(*c.HAZE_ALPHA), rng.uniform(*c.HAZE_GRAY)
            x = (1 - a) * x + a * gray
            n += 1
        if rng.random() < p:
            hsv = cv2.cvtColor(np.clip(x, 0, 255) / 255.0, cv2.COLOR_BGR2HSV)
            hsv[..., 0] = (hsv[..., 0] + rng.uniform(-c.HUE_DEG, c.HUE_DEG)) % 360.0
            hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(*c.SAT), 0, 1)
            x = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255.0
            n += 1
        if rng.random() < p:
            m = x.mean()
            x = (x - m) * rng.uniform(*c.CONTRAST) + m
            n += 1
        return np.clip(x, 0, 255), n

    def _tile(self, donor, box, size, rng):
        """ONLY-BG-T (Xiao et al. 2021, Appendix A): the largest strip outside the box, tiled."""
        x1, y1, x2, y2 = box
        a = self._arr(donor, 'plate')
        H, W = a.shape[:2]
        cand = [((0, 0, W, y1)), ((0, y2, W, H)), ((0, 0, x1, H)), ((x2, 0, W, H))]
        sx1, sy1, sx2, sy2 = max(cand, key=lambda s: (s[2] - s[0]) * (s[3] - s[1]))
        if min(sx2 - sx1, sy2 - sy1) < TILE_MIN:
            return None
        strip = np.array(a[sy1:sy2, sx1:sx2])
        w, h = size
        ys = np.arange(h) % strip.shape[0]
        xs = np.arange(w) % strip.shape[1]
        return strip[ys][:, xs]

    @staticmethod
    def _patch_shuffle(reg, rng, ps=16):
        h, w = reg.shape[:2]
        gy, gx = -(-h // ps), -(-w // ps)
        pad = np.pad(reg, ((0, gy * ps - h), (0, gx * ps - w), (0, 0)), mode='edge')
        p = pad.reshape(gy, ps, gx, ps, 3).swapaxes(1, 2).reshape(gy * gx, ps, ps, 3)
        p = p[rng.permutation(len(p))]
        return p.reshape(gy, gx, ps, ps, 3).swapaxes(1, 2).reshape(gy * ps, gx * ps, 3)[:h, :w]

    def make_bg(self, kind, donor, box, size, seed):
        """Background (uint8 BGR, h x w) of one kind. Returns (bg, changed). Deterministic in seed."""
        rng = np.random.default_rng(seed)
        w, h = size
        if kind in ('plate', 'plate_photo', 'gauss', 'hist'):
            reg = self._region(donor, 'plate', box)
        if kind == 'plate':
            return reg, False
        if kind == 'plate_photo':
            x, n = self._photo(reg, rng)
            return (x + 0.5).astype(np.uint8), n > 0
        if kind == 'gauss':
            mean = self._region(donor, 'mean', box).astype(np.float32)
            std = self._region(donor, 'std', box).astype(np.float32)
            x = mean + std * rng.standard_normal(mean.shape, dtype=np.float32)
            return (np.clip(x, 0, 255) + 0.5).astype(np.uint8), True
        if kind == 'tile':
            if rng.random() < 0.5:
                t = self._tile(donor, box, size, rng)
                if t is not None:
                    return t, True
            return self._patch_shuffle(self._region(donor, 'plate', box), rng), True
        if kind == 'hist':
            idx = ((reg[..., 0] >> 4).astype(np.int32) << 8) | ((reg[..., 1] >> 4).astype(np.int32) << 4) | (reg[..., 2] >> 4)
            cdf = np.cumsum(np.bincount(idx.ravel(), minlength=4096)).astype(np.float64)
            b = np.minimum(np.searchsorted(cdf, rng.random(h * w) * cdf[-1], side='right'), 4095)
            col = np.stack([(b >> 8) & 15, (b >> 4) & 15, b & 15], 1) * 16.0 + rng.uniform(0, 16, (h * w, 3))
            x = cv2.GaussianBlur(col.reshape(h, w, 3).astype(np.float32), (0, 0), 1.5)
            return (np.clip(x, 0, 255) + 0.5).astype(np.uint8), True
        raise ValueError(kind)

    # ── one composite ────────────────────────────────────────────────────────
    def compose(self, img, key, rng, kind, donor=None, seed=None, fg_aug=True):
        """Composite of the crop `img` (PIL) with the background `kind`.

        Returns (PIL image, info) or (None, None) when the crop has no valid mask or no donor.
        info: kind, donor, other_session, exact. `kind` 'adv' resolves through the table.
        The random numbers for the vessel and the donor come from `rng`; the background from `seed`.
        """
        clip, session, pid, x1, y1, x2, y2, cw, ch = self.meta[key]
        box = (x1, y1, x2, y2)
        fg = np.asarray(img)[..., ::-1]
        if fg.shape[:2] != (ch, cw):
            return None, None
        mask = self.read_mask(key, (cw, ch))
        if mask is None:
            return None, None
        if kind == 'adv':
            rows = self.adv.get(pid)
            if rows:
                kind, donor, seed = rows[int(rng.integers(len(rows)))]
                if not self._donor_ok(donor, box) or donor == clip:
                    kind, donor, seed = 'plate_photo', None, None
            else:
                kind, donor, seed = 'plate_photo', None, None
        if donor is None:
            donor = self.pick_donor(rng, clip, box)
            if donor is None:
                return None, None
        if seed is None:
            seed = int(rng.integers(2 ** 31))
        bg, changed = self.make_bg(kind, donor, box, (cw, ch), seed)
        if bg.shape[:2] != (ch, cw):
            return None, None
        flipped = lit = False
        c = self.c
        if fg_aug:
            if rng.random() < c.FG_FLIP_PROB:
                fg, mask, flipped = fg[:, ::-1], np.ascontiguousarray(mask[:, ::-1]), True
            if rng.random() < c.FG_LIGHT_PROB:
                t = rng.uniform(*c.FG_TEMP)
                fg = np.clip(fg.astype(np.float32) * rng.uniform(*c.FG_GAIN) * np.array([1 / t, 1.0, t], np.float32), 0, 255)
                lit = True
        self.last_flip = flipped
        out = composite(fg, bg, alpha_of(mask, c.FEATHER_SIGMA))
        # The evaluation arms are JPEG-coded (shortcut_arms.write_arm, quality shortcut_common.JPEG_QUALITY),
        # so a swapped training crop must be too: no clean-texture cue.
        out = cv2.imdecode(cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1], cv2.IMREAD_COLOR)
        other = self.donor_session[donor] != session
        exact = kind in CIRC_KINDS and not changed and not flipped and not lit and other
        info = {'kind': kind, 'donor': donor, 'other_session': other, 'exact': exact, 'seed': seed}
        return Image.fromarray(np.ascontiguousarray(out[..., ::-1])), info

    # ── the transform ────────────────────────────────────────────────────────
    def check_coverage(self, paths):
        missing = [p for p in paths if Path(p).stem not in self.meta]
        assert not missing, '{} train crops are not in the crop table, e.g. {}'.format(len(missing), missing[:3])

    def _log(self, pid, swapped, info):
        if self._log_fd is not None:
            line = '{} {} {} {} {}\n'.format(pid, int(swapped), info['kind'] if info else '-',
                                            int(bool(info and info['other_session'] and info['kind'] == 'plate')),
                                            int(bool(info and info['exact'])))
            os.write(self._log_fd, line.encode())

    def __call__(self, img, img_path):
        if self.prob <= 0:
            return img  # before any random generator
        return self._apply(img, img_path, self.prob)

    def swap_forced(self, img, img_path):
        """View 2 of MODEL.BG_CONSIST: the swap with probability 1. Returns the input object itself
        when the crop has no valid mask or no donor, so `out is img` means no swap."""
        return self._apply(img, img_path, 1.0)

    def _apply(self, img, img_path, prob):
        self.last_flip = False
        self._ensure_proc()
        key = Path(img_path).stem
        pid = self.meta[key][2]
        if self.mask_ok is not None and key not in self.mask_ok:
            self._log(pid, False, None)
            return img  # no valid mask: keep the home background (no random number)
        rng = self.rng
        if rng.random() >= prob:
            self._log(pid, False, None)
            return img
        kind = self.kinds[int(rng.choice(len(self.kinds), p=self.weights))]
        out, info = self.compose(img, key, rng, kind)
        if out is None:
            self._log(pid, False, None)
            return img
        self._log(pid, True, info)
        return out


# ── curriculum ───────────────────────────────────────────────────────────────
def prob_for_epoch(c, epoch):
    """Swap probability of the 1-based `epoch` (INPUT.BG_SWAP.PROB_SCHEDULE). '' gives c.PROB.
    'linear': c.PROB up to epoch PROB_EPOCHS[0], a linear fall to c.PROB_END at PROB_EPOCHS[1], then c.PROB_END."""
    if not c.PROB_SCHEDULE:
        return float(c.PROB)
    assert c.PROB_SCHEDULE == 'linear', c.PROB_SCHEDULE
    start, end = c.PROB_EPOCHS
    assert end > start, c.PROB_EPOCHS
    t = min(max((epoch - start) / (end - start), 0.0), 1.0)
    return float(c.PROB) + (float(c.PROB_END) - float(c.PROB)) * t


# ── statistics ───────────────────────────────────────────────────────────────
def aggregate_stats(stats_dir, classes_csv, out_jsonl, last_epoch=None, delete=True):
    """Sum the worker logs of each epoch to one JSON line in out_jsonl. Returns the lines written.

    Workers of one epoch share the base seed (the file name prefix). Epochs are ordered by the
    newest modification time of their logs. last_epoch numbers the newest epoch, the others count
    backwards from it. Without last_epoch the number continues from the lines in out_jsonl.
    """
    stats_dir, out_jsonl = Path(stats_dir), Path(out_jsonl)
    groups = {}
    for f in stats_dir.glob('*.log'):
        groups.setdefault(f.name.rsplit('_', 1)[0], []).append(f)
    if not groups:
        return []
    cls = {}
    if classes_csv and Path(classes_csv).is_file():
        with open(classes_csv, newline='') as fh:
            cls = {int(r['pid']): r['cls'] for r in csv.DictReader(fh) if r['split'] == 'train'}
    order = sorted(groups, key=lambda g: max(f.stat().st_mtime for f in groups[g]))
    first = (last_epoch - len(order) + 1) if last_epoch is not None else (
        sum(1 for _ in open(out_jsonl)) + 1 if out_jsonl.is_file() else 1)
    lines = []
    for i, g in enumerate(order):
        n = swaps = plate_other = exact = 0
        kinds, c_n, c_s = {}, {}, {}
        for f in groups[g]:
            for ln in f.read_text().splitlines():
                p = ln.split()
                if len(p) != 5:
                    continue  # a line cut by a kill
                pid, sw, kind, po, ex = int(p[0]), int(p[1]), p[2], int(p[3]), int(p[4])
                n += 1
                swaps += sw
                plate_other += po
                exact += ex
                if sw:
                    kinds[kind] = kinds.get(kind, 0) + 1
                k = cls.get(pid, '?')
                c_n[k], c_s[k] = c_n.get(k, 0) + 1, c_s.get(k, 0) + sw
        rec = {'epoch': first + i, 'samples': n, 'swaps': swaps, 'swap_rate': round(swaps / max(n, 1), 4),
               'kinds': kinds, 'plate_other_session_share': round(plate_other / max(swaps, 1), 4),
               'exact_share': round(exact / max(swaps, 1), 4),
               'swap_rate_by_class': {k: round(c_s[k] / c_n[k], 3) for k in sorted(c_n)}, 'workers': len(groups[g])}
        lines.append(rec)
        if delete:
            for f in groups[g]:
                f.unlink()
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, 'a') as fh:
        for rec in lines:
            fh.write(json.dumps(rec) + '\n')
    return lines
