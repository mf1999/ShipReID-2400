import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .bases import ImageDataset
from timm.data.random_erasing import RandomErasing
from .sampler import RandomIdentitySampler, SameClipIdentitySampler
from .dukemtmcreid import DukeMTMCreID
from .market1501 import Market1501
from .msmt17 import MSMT17
from .sampler_ddp import RandomIdentitySampler_DDP
import torch.distributed as dist
from .occ_duke import OCC_DukeMTMCreID
from .vehicleid import VehicleID
from .veri import VeRi
from .ship import ShipReID2400, VesselReID, VesselReIDSmoke, SibenikVesselReID

__factory = {
    'market1501': Market1501,
    'dukemtmc': DukeMTMCreID,
    'msmt17': MSMT17,
    'occ_duke': OCC_DukeMTMCreID,
    'veri': VeRi,
    'VehicleID': VehicleID,
    'ShipReID2400': ShipReID2400,
    'VesselReID': VesselReID,
    'VesselReIDSmoke': VesselReIDSmoke,
    'SibenikVesselReID': SibenikVesselReID,

}

def train_collate_fn(batch):
    """
    # collate_fn这个函数的输入就是一个list，list的长度是一个batch size，list中的每个元素都是__getitem__得到的结果
    """
    imgs, pids, camids, viewids , _ = zip(*batch)
    pids = torch.tensor(pids, dtype=torch.int64)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, viewids,

def val_collate_fn(batch):
    imgs, pids, camids, viewids, img_paths = zip(*batch)
    viewids = torch.tensor(viewids, dtype=torch.int64)
    camids_batch = torch.tensor(camids, dtype=torch.int64)
    return torch.stack(imgs, dim=0), pids, camids, camids_batch, viewids, img_paths

def make_dataloader(cfg):
    train_transforms = T.Compose([
            T.Resize(cfg.INPUT.SIZE_TRAIN, interpolation=3),
            T.RandomHorizontalFlip(p=cfg.INPUT.PROB),
            T.Pad(cfg.INPUT.PADDING),
            T.RandomCrop(cfg.INPUT.SIZE_TRAIN),
            T.ToTensor(),
            T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD),
            RandomErasing(probability=cfg.INPUT.RE_PROB, mode='pixel', max_count=1, device='cpu'),
            # RandomErasing(probability=cfg.INPUT.RE_PROB, mean=cfg.INPUT.PIXEL_MEAN)
        ])

    val_transforms = T.Compose([
        T.Resize(cfg.INPUT.SIZE_TEST),
        T.ToTensor(),
        T.Normalize(mean=cfg.INPUT.PIXEL_MEAN, std=cfg.INPUT.PIXEL_STD)
    ])

    num_workers = cfg.DATALOADER.NUM_WORKERS

    dataset = __factory[cfg.DATASETS.NAMES](root=cfg.DATASETS.ROOT_DIR, dataset_dir=cfg.DATASETS.NAMES)
    
    # F3 clip-aware proxies and same-clip sampler (ported from CLIP-ReID): the clip index goes into
    # the 4th field of the train tuples (viewid, read only with MODEL.SIE_VIEW). Off = no change.
    proxy_on = cfg.MODEL.CLIP_PROXY.WEIGHT > 0
    if proxy_on or cfg.DATALOADER.SAME_CLIP_NEG:
        from loss import clip_proxy
        assert cfg.MODEL.CLIP_PROXY.CLIP_TABLE, 'F3 needs MODEL.CLIP_PROXY.CLIP_TABLE'
        assert not cfg.MODEL.SIE_VIEW and not cfg.MODEL.DIST_TRAIN
        assert not cfg.DATALOADER.SAME_CLIP_NEG or 'triplet' in cfg.DATALOADER.SAMPLER, \
            'DATALOADER.SAME_CLIP_NEG needs a triplet sampler (DATALOADER.SAMPLER)'
        dataset.train, clip_names = clip_proxy.assign_clips(
            dataset.train, clip_proxy.load_clip_table(cfg.MODEL.CLIP_PROXY.CLIP_TABLE))

    train_set = ImageDataset(dataset.train, train_transforms)
    assert cfg.MODEL.BG_CONSIST.WEIGHT == 0 and not cfg.INPUT.BG_SWAP.PROB_SCHEDULE, 'not ported'
    if cfg.INPUT.BG_SWAP.PROB > 0:   # F1 background swap; off = no object, no random number
        from .bg_swap import BgSwap
        train_set.pre_transform = BgSwap(cfg)
        train_set.pre_transform.check_coverage([p for p, _, _, _ in dataset.train])
        train_set.pre_transform.reset_if_fresh(cfg.OUTPUT_DIR)
    train_set_normal = ImageDataset(dataset.train, val_transforms)
    proxy_data = None
    if proxy_on:   # proxy tables and the loader that builds the memory (test transform, no shuffle)
        proxy_data = clip_proxy.make_proxies(dataset.train) + (DataLoader(
            train_set_normal, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
            collate_fn=train_collate_fn),)
    num_classes = dataset.num_train_pids
    cam_num = dataset.num_train_cams
    view_num = dataset.num_train_vids

    if 'triplet' in cfg.DATALOADER.SAMPLER:
        if cfg.MODEL.DIST_TRAIN:
            print('DIST_TRAIN START')
            mini_batch_size = cfg.SOLVER.IMS_PER_BATCH // dist.get_world_size()
            data_sampler = RandomIdentitySampler_DDP(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            batch_sampler = torch.utils.data.sampler.BatchSampler(data_sampler, mini_batch_size, True)
            train_loader = torch.utils.data.DataLoader(
                train_set,
                num_workers=num_workers,
                batch_sampler=batch_sampler,
                collate_fn=train_collate_fn,
                pin_memory=True,
            )
        else:
            if cfg.DATALOADER.SAME_CLIP_NEG:
                sampler = SameClipIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE,
                                                  cfg.DATALOADER.SAME_CLIP_PAIRS, cfg.DATALOADER.SAME_CLIP_EVERY)
            else:
                sampler = RandomIdentitySampler(dataset.train, cfg.SOLVER.IMS_PER_BATCH, cfg.DATALOADER.NUM_INSTANCE)
            train_loader = DataLoader(
                train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH,
                sampler=sampler,
                num_workers=num_workers, collate_fn=train_collate_fn
            )
    elif cfg.DATALOADER.SAMPLER == 'softmax':
        print('using softmax sampler')
        train_loader = DataLoader(
            train_set, batch_size=cfg.SOLVER.IMS_PER_BATCH, shuffle=True, num_workers=num_workers,
            collate_fn=train_collate_fn
        )
    else:
        print('unsupported sampler! expected softmax or triplet but got {}'.format(cfg.SAMPLER))

    val_set = ImageDataset(dataset.val_query + dataset.gallery, val_transforms)

    val_loader = DataLoader(
        val_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )

    test_set = ImageDataset(dataset.test_query + dataset.gallery, val_transforms)

    test_loader = DataLoader(
        test_set, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )

    train_loader_normal = DataLoader(
        train_set_normal, batch_size=cfg.TEST.IMS_PER_BATCH, shuffle=False, num_workers=num_workers,
        collate_fn=val_collate_fn
    )
    train_loader.proxy_data = proxy_data   # read by do_train (F3); an attribute keeps the return tuple
    return train_loader, train_loader_normal, val_loader, test_loader, len(dataset.val_query), len(dataset.test_query), num_classes, cam_num, view_num
