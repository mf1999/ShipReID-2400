from torch.utils.data.sampler import Sampler
from collections import defaultdict
import copy
import random
import numpy as np

class RandomIdentitySampler(Sampler):
    """
    Randomly sample N identities, then for each identity,
    randomly sample K instances, therefore batch size is N*K.
    Args:
    - data_source (list): list of (img_path, pid, camid).
    - num_instances (int): number of instances per identity in a batch.
    - batch_size (int): number of examples in a batch.
    """

    def __init__(self, data_source, batch_size, num_instances):
        self.data_source = data_source
        self.batch_size = batch_size
        self.num_instances = num_instances
        self.num_pids_per_batch = self.batch_size // self.num_instances
        self.index_dic = defaultdict(list) #dict with list value
        #{783: [0, 5, 116, 876, 1554, 2041],...,}
        for index, (_, pid, _, _) in enumerate(self.data_source):
            self.index_dic[pid].append(index)
        self.pids = list(self.index_dic.keys())

        # estimate number of examples in an epoch
        self.length = 0
        for pid in self.pids:
            idxs = self.index_dic[pid]
            num = len(idxs)
            if num < self.num_instances:
                num = self.num_instances
            self.length += num - num % self.num_instances

    def __iter__(self):
        batch_idxs_dict = defaultdict(list)

        for pid in self.pids:
            idxs = copy.deepcopy(self.index_dic[pid])
            if len(idxs) < self.num_instances:
                idxs = np.random.choice(idxs, size=self.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == self.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(self.pids)
        final_idxs = []

        while len(avai_pids) >= self.num_pids_per_batch:
            selected_pids = random.sample(avai_pids, self.num_pids_per_batch)
            for pid in selected_pids:
                batch_idxs = batch_idxs_dict[pid].pop(0)
                final_idxs.extend(batch_idxs)
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length


class SameClipIdentitySampler(Sampler):
    """P x K sampler that puts identities of one clip together (F3 same-clip negatives).

    The rule:
    - Make the K-crop chunks of each identity exactly as RandomIdentitySampler does
      (the same random draws in the same order).
    - The clip of an identity is its clip with the most crops (viewid of the train tuple =
      clip index, set by clip_proxy.assign_clips).
    - For each batch, draw up to `clip_pairs` different clips that have two or more
      identities with unused chunks (probability proportional to that number) and take two
      random identities of each. Fill the other places of the P with random identities that
      have unused chunks, as RandomIdentitySampler.
    - Stop when fewer than P identities with unused chunks remain, as the original.
    So every identity gets as many batches per epoch as chunks, as with the original. The
    pairs are rarer at the end of an epoch, when the identities of crowded clips are used up.

    Args:
    - data_source (list): list of (img_path, pid, camid, clip), pid relabelled.
    - batch_size (int): P * K.
    - num_instances (int): K.
    - clip_pairs (int): clips with two identities in each pair batch.
    - every (int): a pair batch every `every` batches, the others are random (ShipReID-2400 port:
      batch 4 = 2 ids x 2 holds only one pair, so every=2 keeps half the ids in pairs).
    """

    def __init__(self, data_source, batch_size, num_instances, clip_pairs, every=1):
        assert batch_size % num_instances == 0, (batch_size, num_instances)
        self.base = RandomIdentitySampler(data_source, batch_size, num_instances)
        self.num_pids_per_batch = self.base.num_pids_per_batch
        assert 2 * clip_pairs <= self.num_pids_per_batch, (clip_pairs, self.num_pids_per_batch)
        self.clip_pairs = clip_pairs
        assert every >= 1, every
        self.every = every
        self.length = self.base.length
        crops = defaultdict(lambda: defaultdict(int))   # pid -> clip -> crops
        for _, pid, _, clip in data_source:
            crops[pid][clip] += 1
        self.pid_clip = {pid: max(sorted(c), key=c.get) for pid, c in crops.items()}

    def __iter__(self):
        base = self.base
        batch_idxs_dict = defaultdict(list)
        for pid in base.pids:
            idxs = copy.deepcopy(base.index_dic[pid])
            if len(idxs) < base.num_instances:
                idxs = np.random.choice(idxs, size=base.num_instances, replace=True)
            random.shuffle(idxs)
            batch_idxs = []
            for idx in idxs:
                batch_idxs.append(idx)
                if len(batch_idxs) == base.num_instances:
                    batch_idxs_dict[pid].append(batch_idxs)
                    batch_idxs = []

        avai_pids = copy.deepcopy(base.pids)
        by_clip = defaultdict(list)   # clip -> pids with unused chunks
        for pid in avai_pids:
            by_clip[self.pid_clip[pid]].append(pid)
        final_idxs = []

        n_batch = -1
        while len(avai_pids) >= self.num_pids_per_batch:
            n_batch += 1
            selected = []
            for _ in range(self.clip_pairs if n_batch % self.every == 0 else 0):
                clips = [c for c in sorted(by_clip) if len(by_clip[c]) >= 2
                         and not set(by_clip[c]) & set(selected)]
                if not clips:
                    break
                c = random.choices(clips, weights=[len(by_clip[c]) for c in clips])[0]
                selected += random.sample(by_clip[c], 2)
            rest = [p for p in avai_pids if p not in selected]
            selected += random.sample(rest, self.num_pids_per_batch - len(selected))
            for pid in selected:
                final_idxs.extend(batch_idxs_dict[pid].pop(0))
                if len(batch_idxs_dict[pid]) == 0:
                    avai_pids.remove(pid)
                    by_clip[self.pid_clip[pid]].remove(pid)

        return iter(final_idxs)

    def __len__(self):
        return self.length

