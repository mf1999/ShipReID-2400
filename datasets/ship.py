# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

import glob
import re

import os.path as osp

from .bases import BaseImageDataset
from collections import defaultdict
import pickle
class ShipReID2400(BaseImageDataset):
    """
    ShipReID2400

    Dataset statistics:
    # identities: 2400
    # images: 12988 (train) + 691 (val query) + 706 (test query) + 4253 (gallery)
    """
    dataset_dir = 'ShipReID-2400'

    def __init__(self, root='', dataset_dir=None, verbose=True, pid_begin = 0, **kwargs):
        super(ShipReID2400, self).__init__()
        if dataset_dir is not None:
            self.dataset_dir = dataset_dir
        self.dataset_dir = osp.join(root, self.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.val_query_dir = osp.join(self.dataset_dir, 'val_query')
        self.test_query_dir = osp.join(self.dataset_dir, 'test_query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()
        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, relabel=True)
        test_query = self._process_dir(self.test_query_dir, relabel=False)
        val_query = self._process_dir(self.val_query_dir, relabel=False)
        gallery = self._process_dir(self.gallery_dir, relabel=False)

        if verbose:
            print("=> ShipReID-2400 loaded")
            self.print_dataset_statistics(train, test_query, val_query, gallery)

        self.train = train
        self.test_query = test_query
        self.val_query = val_query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_test_query_pids, self.num_test_query_imgs, self.num_test_query_cams, self.num_test_query_vids = self.get_imagedata_info(self.test_query)
        self.num_val_query_pids, self.num_val_query_imgs, self.num_val_query_cams, self.num_val_query_vids = self.get_imagedata_info(self.val_query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _check_before_run(self):
        """Check if all files are available before going deeper"""
        if not osp.exists(self.dataset_dir):
            raise RuntimeError("'{}' is not available".format(self.dataset_dir))
        if not osp.exists(self.train_dir):
            raise RuntimeError("'{}' is not available".format(self.train_dir))
        if not osp.exists(self.test_query_dir):
            raise RuntimeError("'{}' is not available".format(self.test_query_dir))
        if not osp.exists(self.val_query_dir):
            raise RuntimeError("'{}' is not available".format(self.val_query_dir))
        if not osp.exists(self.gallery_dir):
            raise RuntimeError("'{}' is not available".format(self. gallery_dir))            

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d+)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            assert 0 <= pid <= 2400  
            assert 1 <= camid <= 8
            camid -= 1  # index starts from 0
            if relabel: pid = pid2label[pid]

            dataset.append((img_path, self.pid_begin + pid, camid, 0))
        return dataset
    
    def print_dataset_statistics(self, train, test_query, val_query, gallery):
        num_train_pids, num_train_imgs, num_train_cams, num_train_views = self.get_imagedata_info(train)
        num_test_query_pids, num_test_query_imgs, num_test_query_cams, num_train_views = self.get_imagedata_info(test_query)
        num_val_query_pids, num_val_query_imgs, num_val_query_cams, num_train_views = self.get_imagedata_info(val_query)
        num_gallery_pids, num_gallery_imgs, num_gallery_cams, num_train_views = self.get_imagedata_info(gallery)

        print("Dataset statistics:")
        print("  --------------------------------------------")
        print("  subset        | # ids | # images | # cameras")
        print("  --------------------------------------------")
        print("  train         | {:5d} | {:8d} | {:9d}".format(num_train_pids, num_train_imgs, num_train_cams))
        print("  test_query    | {:5d} | {:8d} | {:9d}".format(num_test_query_pids, num_test_query_imgs, num_test_query_cams))
        print("  val_query     | {:5d} | {:8d} | {:9d}".format(num_val_query_pids, num_val_query_imgs, num_val_query_cams))
        print("  gallery       | {:5d} | {:8d} | {:9d}".format(num_gallery_pids, num_gallery_imgs, num_gallery_cams))
        print("  --------------------------------------------")

class VesselReID(ShipReID2400):
    """VesselReID dataset adapter for ShipReID-2400 training pipeline.

    Use DATASETS.NAMES = ('VesselReID') and set DATASETS.ROOT_DIR to the
    parent of the 'VesselReID' data directory (which must contain the four
    standard sub-folders: bounding_box_train, val_query, test_query,
    bounding_box_test).
    """
    dataset_dir = 'VesselReID'

    def __init__(self, root='', dataset_dir=None, **kwargs):
        # Ignore dataset_dir passed by make_dataloader (it passes DATASETS.NAMES);
        # use our class-level dataset_dir instead.
        super(VesselReID, self).__init__(root=root, dataset_dir=self.__class__.dataset_dir, **kwargs)

    def _process_dir(self, dir_path, relabel=False):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d+)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if relabel:
                pid = pid2label[pid]
            camid -= 1  # index starts from 0
            dataset.append((img_path, self.pid_begin + pid, camid, 0))
        return dataset


class VesselReIDSmoke(VesselReID):
    """10-vessel smoke-test subset of VesselReID."""
    dataset_dir = 'VesselReID-smoke'


class SibenikVesselReID(VesselReID):
    """Šibenik harbour vessel ReID dataset built by
    SibenikReID/scripts/build_dataset.py. Same four-folder layout as
    VesselReID; camid is the recording session index (1-5). Set
    DATASETS.NAMES = ('SibenikVesselReID') and DATASETS.ROOT_DIR to the
    SibenikReID/ directory in the AnalizaDinamicnihScena repo -- the dataset
    itself is SibenikReID/dataset/, and everything that produced it (scripts,
    logs, model, caches, README) sits beside it.

    Single-camera caveat / eval protocol
    ------------------------------------
    Each identity is a (session, clip, track) tuple, so every identity lives in
    exactly one camera/session. utils/metrics.py::eval_func discards, for each
    query, every gallery crop sharing the query's (pid, camid) -- intended to
    force cross-camera matching. On single-camera data that discards *every*
    true match for *every* query, leaving num_valid_q == 0 and tripping the
    assert "all query identities do not appear in gallery" at the first
    EVAL_PERIOD. Mirrors the fix in CLIP-ReID/datasets/sibenik.py: give query
    (val_query, test_query) and gallery disjoint camids (query -> 0,
    gallery -> 1) so the same-camera removal never fires. Train keeps its real
    session camid (unused unless SIE_CAMERA is on -- which must stay OFF here,
    see configs/ship/vit_sibenik.yml).
    """
    dataset_dir = 'dataset'

    def __init__(self, root='', dataset_dir=None, verbose=True, pid_begin=0, **kwargs):
        # Bypass VesselReID.__init__/ShipReID2400.__init__ (no camid-override
        # support) to assign disjoint query/gallery camids -- see class docstring.
        BaseImageDataset.__init__(self)
        self.dataset_dir = osp.join(root, self.__class__.dataset_dir)
        self.train_dir = osp.join(self.dataset_dir, 'bounding_box_train')
        self.val_query_dir = osp.join(self.dataset_dir, 'val_query')
        self.test_query_dir = osp.join(self.dataset_dir, 'test_query')
        self.gallery_dir = osp.join(self.dataset_dir, 'bounding_box_test')

        self._check_before_run()
        self.pid_begin = pid_begin
        train = self._process_dir(self.train_dir, relabel=True)
        test_query = self._process_dir(self.test_query_dir, relabel=False, cam_override=0)
        val_query = self._process_dir(self.val_query_dir, relabel=False, cam_override=0)
        gallery = self._process_dir(self.gallery_dir, relabel=False, cam_override=1)

        if verbose:
            print("=> SibenikVesselReID loaded")
            self.print_dataset_statistics(train, test_query, val_query, gallery)

        self.train = train
        self.test_query = test_query
        self.val_query = val_query
        self.gallery = gallery

        self.num_train_pids, self.num_train_imgs, self.num_train_cams, self.num_train_vids = self.get_imagedata_info(self.train)
        self.num_test_query_pids, self.num_test_query_imgs, self.num_test_query_cams, self.num_test_query_vids = self.get_imagedata_info(self.test_query)
        self.num_val_query_pids, self.num_val_query_imgs, self.num_val_query_cams, self.num_val_query_vids = self.get_imagedata_info(self.val_query)
        self.num_gallery_pids, self.num_gallery_imgs, self.num_gallery_cams, self.num_gallery_vids = self.get_imagedata_info(self.gallery)

    def _process_dir(self, dir_path, relabel=False, cam_override=None):
        img_paths = glob.glob(osp.join(dir_path, '*.jpg'))
        pattern = re.compile(r'([-\d]+)_c(\d+)')

        pid_container = set()
        for img_path in sorted(img_paths):
            pid, _ = map(int, pattern.search(img_path).groups())
            pid_container.add(pid)
        pid2label = {pid: label for label, pid in enumerate(pid_container)}
        dataset = []
        for img_path in sorted(img_paths):
            pid, camid = map(int, pattern.search(img_path).groups())
            if relabel:
                pid = pid2label[pid]
            camid -= 1  # index starts from 0
            if cam_override is not None:
                camid = cam_override  # disjoint query/gallery camids (see class docstring)
            dataset.append((img_path, self.pid_begin + pid, camid, 0))
        return dataset
