import logging
import os
import time
import torch
import torch.nn as nn
from utils.meter import AverageMeter
from utils.metrics import R1_mAP_eval
import torch.amp as amp
import torch.distributed as dist
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os.path as osp


class TwoFeat(nn.Module):
    """Eval view of the dual model for the hooks and the proxy memory (ported from CLIP-ReID): the
    forward returns only the 'two' test feature (global + part), the feature that the Sibenik eval
    ranks with (SibenikReID/scripts/eval_clean_queries.py, headline branch 'two')."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[2]


def _load_hook(spec):
    """'<abs path>/file.py:function' -> the function, or None for ''."""
    if not spec:
        return None
    import importlib.util
    path, fn = spec.rsplit(':', 1)
    mod_spec = importlib.util.spec_from_file_location('eval_hook_' + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    return getattr(mod, fn)


def _run_hook(fn, model, cfg, epoch, logger):
    """Copy of CLIP-ReID processor_clipreid_stage2._run_hook: fn(model, cfg, epoch, logger) in eval
    mode with the RNG states restored. A failure is logged and written to
    <OUTPUT_DIR>/HOOK_FAILED_e<epoch>.txt. Training goes on."""
    import random, traceback
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        model.eval()
        with torch.no_grad():
            fn(model, cfg, epoch, logger)
    except Exception:
        tb = traceback.format_exc()
        logger.error('eval hook failed at epoch {}:\n{}'.format(epoch, tb))
        with open(os.path.join(cfg.OUTPUT_DIR, 'HOOK_FAILED_e{}.txt'.format(epoch)), 'w') as fh:
            fh.write(tb)
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
        if states[3] is not None:
            torch.cuda.set_rng_state_all(states[3])
        model.train()
        torch.cuda.empty_cache()


def do_train(cfg,
             model,
             center_criterion,
             train_loader,
             val_loader,
             test_loader,
             optimizer,
             optimizer_center,
             scheduler,
             loss_fn,
             num_val_query, num_test_query, local_rank, start_epoch=1):
    writer = SummaryWriter(cfg.OUTPUT_DIR)

    log_period = cfg.SOLVER.LOG_PERIOD
    checkpoint_period = cfg.SOLVER.CHECKPOINT_PERIOD
    eval_period = cfg.SOLVER.EVAL_PERIOD

    device = "cuda"
    epochs = cfg.SOLVER.MAX_EPOCHS

    logger = logging.getLogger("transreid.train")
    logger.info('start training')
    _LOCAL_PROCESS_GROUP = None

    M = model.M

    if device:
        model.to(local_rank)
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for training'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)  

    loss_meter = AverageMeter()
    token_contrast_meter = AverageMeter()
    id_loss_meter = AverageMeter()
    part_id_loss_meter = AverageMeter()
    tri_loss_meter = AverageMeter()
    part_tri_loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    evaluator = R1_mAP_eval(num_val_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    test_evaluator = R1_mAP_eval(num_test_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM)
    scaler = amp.GradScaler('cuda')

    # Ported from CLIP-ReID (v4.18 F1F3p8 recipe). Both are off by default.
    eval_hook = _load_hook(cfg.SOLVER.EVAL_HOOK)
    two_feat_model = TwoFeat(model)
    proxy_w = cfg.MODEL.CLIP_PROXY.WEIGHT
    if proxy_w > 0:
        from loss.clip_proxy import ProxyMemory
        proxy_pid, proxy_clip, proxy_map, _, _, proxy_loader = train_loader.proxy_data
        proxies = ProxyMemory(cfg, proxy_pid, proxy_clip, proxy_map, device)
        # share of the samples whose clip has two or more proxies (the intra loss is 0 for the rest)
        multi_clip = torch.bincount(proxies.proxy_clip)[proxies.proxy_clip] >= 2
        intra_meter, inter_meter, active_meter = AverageMeter(), AverageMeter(), AverageMeter()

    def proxy_log():   # the two proxy losses (unweighted) and the base loss, '' when the proxies are off
        if proxy_w <= 0:
            return ''
        return ", base: {:.3f}, proxy_intra: {:.3f}, proxy_inter: {:.3f}, intra_active: {:.2f}".format(
            base_meter.avg, intra_meter.avg, inter_meter.avg, active_meter.avg)
    base_meter = AverageMeter()

    # train
    import time
    from datetime import timedelta
    all_start_time = time.monotonic()
    logger.info("model: {}".format(model))

    # Resume support: fast-forward the LR schedule so that epoch `start_epoch`
    # sees the same LR it would have under an uninterrupted run. scheduler is
    # only ever advanced via scheduler.step() at the bottom of each epoch, and
    # get_lr() depends only on last_epoch, so advancing (start_epoch - 1) steps
    # here makes the resumed schedule byte-identical to an uninterrupted run.
    # No-op when start_epoch == 1.
    for _ in range(start_epoch - 1):
        scheduler.step()

    for epoch in range(start_epoch, epochs + 1):
        start_time = time.time()
        loss_meter.reset()
        token_contrast_meter.reset()
        id_loss_meter.reset()
        part_id_loss_meter.reset()
        tri_loss_meter.reset()
        part_tri_loss_meter.reset()
        acc_meter.reset()
        evaluator.reset()
        test_evaluator.reset()
        base_meter.reset()
        if proxy_w > 0:
            if epoch == start_epoch or (epoch - 1) % proxies.period == 0:
                proxies.init(two_feat_model, proxy_loader, logger)
            intra_meter.reset()
            inter_meter.reset()
            active_meter.reset()

        model.train()

        for n_iter, (img, vid, target_cam, target_view) in enumerate(train_loader):
            optimizer.zero_grad()
            optimizer_center.zero_grad()
            img = img.to(device)
            target = vid.to(device)
            proxy_clips = target_view.to(device) if proxy_w > 0 else None   # clip index, see make_dataloader
            if cfg.MODEL.SIE_CAMERA:
                target_cam = target_cam.to(device)
            else: 
                target_cam = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            with amp.autocast('cuda', enabled=True):
                score, part_score, feat, part_feat, part_features = model(img, cam_label=target_cam, view_label=target_view)
                loss, (ID_LOSS, PART_ID_LOSS, TRI_LOSS, PART_TRI_LOSS, TOKEN_CONTRAST_LOSS) = loss_fn(score, part_score, feat, part_feat, part_features, target, target_cam, M=M)
            base_meter.update(loss.item(), img.shape[0])
            if proxy_w > 0:
                # memory feature = the 'two' test feature (TEST.NECK_FEAT 'before'): cat(global + part, proj + part proj)
                proxy_f = proxies.feature_of([None, feat[1] + part_feat[1], feat[2] + part_feat[2]])
                proxy_p = proxies.proxy_of(target, proxy_clips)
                l_intra, l_inter = proxies.losses(proxy_f, proxy_p, epoch)
                loss = loss + proxy_w * (l_intra + proxies.inter_weight * l_inter)

            scaler.scale(loss).backward()
            if proxy_w > 0:   # after the backward pass, as CAP updates in its backward
                proxies.update(proxy_f, proxy_p)
                intra_meter.update(l_intra.item(), img.shape[0])
                inter_meter.update(l_inter.item(), img.shape[0])
                active_meter.update(multi_clip[proxy_p].float().mean().item(), img.shape[0])

            scaler.step(optimizer)
            scaler.update()

            if 'center' in cfg.MODEL.METRIC_LOSS_TYPE:
                for param in center_criterion.parameters():
                    param.grad.data *= (1. / cfg.SOLVER.CENTER_LOSS_WEIGHT)
                scaler.step(optimizer_center)
                scaler.update()
            if isinstance(score, list):
                acc = (score[0].max(1)[1] == target).float().mean()
            else:
                acc = (score.max(1)[1] == target).float().mean()

            token_contrast_meter.update(TOKEN_CONTRAST_LOSS.item(), img.shape[0])
            loss_meter.update(loss.item(), img.shape[0])
            id_loss_meter.update(ID_LOSS.item(), img.shape[0])
            part_id_loss_meter.update(PART_ID_LOSS.item(), img.shape[0])
            tri_loss_meter.update(TRI_LOSS.item(), img.shape[0])
            part_tri_loss_meter.update(PART_TRI_LOSS.item(), img.shape[0])
            acc_meter.update(acc, 1)

            torch.cuda.synchronize()
            if (n_iter + 1) % log_period == 0:
                logger.info("Epoch[{}] Iteration[{}/{}] Loss: {:.3f}, Acc: {:.3f}, Base Lr: {:.2e}"
                            .format(epoch, (n_iter + 1), len(train_loader),
                                    loss_meter.avg, acc_meter.avg, scheduler.get_lr()[0]) + proxy_log())

        scheduler.step()
        end_time = time.time()
        time_per_batch = (end_time - start_time) / (n_iter + 1)

        writer.add_scalar('acc/acc', acc_meter.avg, global_step=epoch)
        writer.add_scalar('loss/TOKEN_CONTRAST_LOSS', token_contrast_meter.avg, global_step=epoch)
        writer.add_scalar('loss/ID_LOSS', id_loss_meter.avg, global_step=epoch)
        writer.add_scalar('loss/PART_ID_LOSS', part_id_loss_meter.avg, global_step=epoch)
        writer.add_scalar('loss/TRI_LOSS', tri_loss_meter.avg, global_step=epoch)
        writer.add_scalar('loss/PART_TRI_LOSS', part_tri_loss_meter.avg, global_step=epoch)


        if cfg.MODEL.DIST_TRAIN:
            pass
        else:
            logger.info("Epoch {} done. Time per batch: {:.3f}[s] Speed: {:.1f}[samples/s]"
                    .format(epoch, time_per_batch, train_loader.batch_size / time_per_batch))

        if epoch % checkpoint_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                pass
            else:
                torch.save(model.state_dict(),
                           os.path.join(cfg.OUTPUT_DIR, cfg.MODEL.NAME + '_{}.pth'.format(epoch)))
                if eval_hook is not None:
                    _run_hook(eval_hook, two_feat_model, cfg, epoch, logger)

        if epoch % eval_period == 0:
            if cfg.MODEL.DIST_TRAIN:
                pass
            else:
                model.eval()
                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        if cfg.MODEL.SIE_CAMERA:
                            camids = camids.to(device)
                        else: 
                            camids = None
                        if cfg.MODEL.SIE_VIEW:
                            target_view = target_view.to(device)
                        else: 
                            target_view = None
                        feat, part_feat, two_feat = model(img, cam_label=camids, view_label=target_view)
                        evaluator.update((feat, part_feat, two_feat, vid, camid))
                global_cmc, global_mAP, part_cmc, part_mAP, two_cmc, two_mAP, _, _, _, _, _ = evaluator.compute()
                logger.info("Val Global Branch Results ")
                logger.info("mAP: {:.1%}".format(global_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, global_cmc[r - 1]))
                logger.info("Val Part Branch Results ")
                logger.info("mAP: {:.1%}".format(part_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, part_cmc[r - 1]))     
                logger.info("Val Two Branch Results ")
                logger.info("mAP: {:.1%}".format(two_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, two_cmc[r - 1]))                          

                for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(test_loader):
                    with torch.no_grad():
                        img = img.to(device)
                        if cfg.MODEL.SIE_CAMERA:
                            camids = camids.to(device)
                        else: 
                            camids = None
                        if cfg.MODEL.SIE_VIEW:
                            target_view = target_view.to(device)
                        else: 
                            target_view = None
                        feat, part_feat, two_feat = model(img, cam_label=camids, view_label=target_view)
                        test_evaluator.update((feat, part_feat, two_feat, vid, camid))
                global_cmc, global_mAP, part_cmc, part_mAP, two_cmc, two_mAP, _, _, _, _, _ = test_evaluator.compute()
                logger.info("Test Global Branch Results ")
                logger.info("mAP: {:.1%}".format(global_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, global_cmc[r - 1]))
                logger.info("Test Part Branch Results ")
                logger.info("mAP: {:.1%}".format(part_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, part_cmc[r - 1]))     
                logger.info("Test Two Branch Results ")
                logger.info("mAP: {:.1%}".format(two_mAP))
                for r in [1, 5, 10]:
                    logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, two_cmc[r - 1]))                                                          
                torch.cuda.empty_cache()

    all_end_time = time.monotonic()
    total_time = timedelta(seconds=all_end_time - all_start_time)
    logger.info("Total running time: {}".format(total_time))
    print(cfg.OUTPUT_DIR)

def do_inference(cfg,
                 model,
                 val_loader,
                 num_val_query,
                 test_loader,
                 num_test_query):
    device = "cuda"
    logger = logging.getLogger("transreid.test")
    logger.info("Enter inferencing")

    evaluator = R1_mAP_eval(num_val_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, cfg=cfg)
    test_evaluator = R1_mAP_eval(num_test_query, max_rank=50, feat_norm=cfg.TEST.FEAT_NORM, cfg=cfg)

    evaluator.reset()
    test_evaluator.reset()

    if device:
        if torch.cuda.device_count() > 1:
            print('Using {} GPUs for inference'.format(torch.cuda.device_count()))
            model = nn.DataParallel(model)
        model.to(device)

    model.eval()

    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(val_loader):
        with torch.no_grad():
            img = img.to(device)
            if cfg.MODEL.SIE_CAMERA:
                camids = camids.to(device)
            else: 
                camids = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            feat, part_feat, two_feat = model(img, cam_label=camids, view_label=target_view)
            evaluator.update((feat, part_feat, two_feat, vid, camid))
    global_cmc, global_mAP, part_cmc, part_mAP, two_cmc, two_mAP, _, _, _, _, _ = evaluator.compute()
    logger.info("Val Global Branch Results ")
    logger.info("mAP: {:.1%}".format(global_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, global_cmc[r - 1]))
    logger.info("Val Part Branch Results ")
    logger.info("mAP: {:.1%}".format(part_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, part_cmc[r - 1]))     
    logger.info("Val Two Branch Results ")
    logger.info("mAP: {:.1%}".format(two_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, two_cmc[r - 1]))                          

    img_path_list = []

    for n_iter, (img, vid, camid, camids, target_view, _) in enumerate(test_loader):
        with torch.no_grad():
            img = img.to(device)
            if cfg.MODEL.SIE_CAMERA:
                camids = camids.to(device)
            else: 
                camids = None
            if cfg.MODEL.SIE_VIEW:
                target_view = target_view.to(device)
            else: 
                target_view = None
            feat, part_feat, two_feat = model(img, cam_label=camids, view_label=target_view)
            test_evaluator.update((feat, part_feat, two_feat, vid, camid))
        img_path_list.extend(_)

    if cfg is not None and cfg.SAVE_NUMPY:
        save_dir = osp.join(cfg.OUTPUT_DIR, 'numpy')
        os.makedirs(save_dir, exist_ok=True)
        np.save(osp.join(save_dir, 'image_paths'), img_path_list)

    global_cmc, global_mAP, part_cmc, part_mAP, two_cmc, two_mAP, _, _, _, _, _ = test_evaluator.compute()
    logger.info("Test Global Branch Results ")
    logger.info("mAP: {:.1%}".format(global_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, global_cmc[r - 1]))
    logger.info("Test Part Branch Results ")
    logger.info("mAP: {:.1%}".format(part_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, part_cmc[r - 1]))     
    logger.info("Test Two Branch Results ")
    logger.info("mAP: {:.1%}".format(two_mAP))
    for r in [1, 5, 10]:
        logger.info("CMC curve, Rank-{:<3}:{:.1%}".format(r, two_cmc[r - 1]))                          
    return global_cmc[0], global_cmc[4]