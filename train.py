# Copyright (C) 2023, Gaussian-Grouping
# Gaussian-Grouping research group, https://github.com/lkeab/gaussian-grouping
# All rights reserved.
#
# ------------------------------------------------------------------------
# Modified from codes in Gaussian-Splatting 
# GRAPHDECO research group, https://team.inria.fr/graphdeco

import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim, loss_cls_3d, distance_consistency_loss
import torch.nn.functional as F
from utils.vote_labels import compute_vote_labels, smooth_vote_labels
import sys
from utils.vote_reliability import (vote_margin, boundary_distance,
                                    cross_frame_consistency, compute_reliability,
                                    multi_view_boundary_distance,
                                    body_geom_reliability)
from utils.void_supervision import build_void_targets, void_weighted_ce
from scene import Scene, GaussianModel
from utils.general_utils import safe_state
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
import wandb
import json
import pdb
from utils.general_utils import save_tensor_as_png
from gaussian_renderer import render, network_gui

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from, use_wandb):
    first_iter = 0
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    num_classes = dataset.num_classes
    # When void is enabled in the config, the classifier has one extra output
    # channel for abstaining Gaussians (2D rendering still uses num_classes).
    num_output_classes = num_classes + (1 if getattr(opt, "use_void", False) else 0)
    print("Num classes: ", num_classes, "(+void)" if num_output_classes > num_classes else "")
    classifier = torch.nn.Conv2d(gaussians.num_objects, num_output_classes, kernel_size=1)
    cls_criterion = torch.nn.CrossEntropyLoss(reduction='none')
    cls_optimizer = torch.optim.Adam(classifier.parameters(), lr=5e-4)
    classifier.cuda()
    if checkpoint:
        if checkpoint.lower().endswith(".ply"):
            # Fine-tune from a saved Gaussian PLY + sibling classifier.pth.
            # The current training code only saves a PLY at final iterations,
            # so this path avoids requiring a separate .pth optimizer checkpoint.
            gaussians.load_ply(checkpoint)
            gaussians.training_setup(opt)
            first_iter = 0
            # load_ply restores optimizable parameters but not densification
            # bookkeeping tensors, which were sized for the initial point cloud.
            n_pts = gaussians.get_xyz.shape[0]
            gaussians.max_radii2D = torch.zeros((n_pts,), device="cuda")
            gaussians.xyz_gradient_accum = torch.zeros((n_pts, 1), device="cuda")
            gaussians.denom = torch.zeros((n_pts, 1), device="cuda")
            clf_path = os.path.join(
                os.path.dirname(checkpoint), "classifier.pth")
            if os.path.exists(clf_path):
                classifier.load_state_dict(torch.load(clf_path, map_location="cuda"))
                print(f"loaded classifier from {clf_path}")
        else:
            (model_params, first_iter) = torch.load(checkpoint)
            gaussians.restore(model_params, opt)

    # --- P0: per-Gaussian vote supervision ---------------------------------
    # Project every Gaussian into all training views, sample the DEVA id at
    # that pixel and vote.  Reliability is recomputed after densification
    # finishes so cloned/split children are judged on their final geometry.
    def refresh_vote_reliability():
        xyz = gaussians.get_xyz.detach()
        torch.cuda.empty_cache()
        if need_dist:
            vl, vc, vt, vd = compute_vote_labels(
                xyz, cams, num_classes,
                vote_threshold=getattr(opt, "vote_threshold", 0.5),
                min_votes=getattr(opt, "vote_min_votes", 3),
                return_dist=True)
            margin = vote_margin(vd)
            if mode in ("st_weighted", "st_geom"):
                bdist = multi_view_boundary_distance(
                    xyz, cams, vl, radius=getattr(opt, "boundary_radius", 3),
                    max_cams=getattr(opt, "boundary_max_cams", 32))
                temporal = cross_frame_consistency(xyz, cams, vl, vt)
            else:
                bdist = torch.ones_like(margin)
                temporal = torch.ones_like(margin)
            geometric = None
            if mode == "st_geom":
                geometric, _ = body_geom_reliability(
                    xyz, vl, vc,
                    d_thresh=getattr(opt, "geom_dist_thresh", 2.5),
                    d_scale=getattr(opt, "geom_dist_scale", 3.0),
                    min_conf=getattr(opt, "geom_min_conf", 0.7),
                    min_cluster=getattr(opt, "geom_min_cluster", 4))
            t, w = compute_reliability(
                vd, vl, vt, margin=margin, boundary=bdist, temporal=temporal,
                geometric=geometric,
                min_votes=getattr(opt, "vote_min_votes", 3),
                low_conf_policy=getattr(opt, "low_conf_policy", "skip"),
                vote_threshold=getattr(opt, "vote_threshold", 0.5),
                weak_weight=getattr(opt, "weak_weight", 0.3),
                neutral_weight=getattr(opt, "neutral_weight", 0.2),
                w_share=getattr(opt, "w_share", 1.0),
                w_margin=getattr(opt, "w_margin", 1.0),
                w_boundary=getattr(opt, "w_boundary", 1.0),
                w_temporal=getattr(opt, "w_temporal", 1.0),
                w_geometric=getattr(opt, "w_geometric", 0.0),
                temperature=getattr(opt, "vote_temperature", 1.0))
            gaussians.vote_labels = vl
            gaussians.vote_conf = vc
            gaussians.vote_dist = t
            gaussians.vote_weight = w
            n_valid = int((vl >= 0).sum())
            extra = (f", mean reliability {float(w[vl >= 0].mean()) if n_valid else 0.0:.2f}"
                     + (f", mean geom {float(geometric[vl >= 0].mean()):.2f}"
                        if geometric is not None and n_valid else ""))
        else:
            vl, vc, vt = compute_vote_labels(
                xyz, cams, num_classes,
                vote_threshold=getattr(opt, "vote_threshold", 0.5),
                min_votes=getattr(opt, "vote_min_votes", 3))
            gaussians.vote_labels = vl
            gaussians.vote_conf = vc
            gaussians.vote_dist = None
            gaussians.vote_weight = None
            n_valid = int((vl >= 0).sum())
            extra = ""
        if getattr(opt, "use_void", False) and gaussians.vote_dist is not None:
            vtarget, vweight, d_body, void = build_void_targets(
                xyz, vl, vc, dist=gaussians.vote_dist, total=vt,
                weight=gaussians.vote_weight,
                vote_threshold=getattr(opt, "vote_threshold", 0.5),
                min_votes=getattr(opt, "vote_min_votes", 3),
                body_dist_thresh=getattr(opt, "void_body_dist_thresh", 0.35),
                body_dist_scale=getattr(opt, "void_body_dist_scale", 0.25),
                low_conf_void=getattr(opt, "void_low_conf", True),
                min_conf=getattr(opt, "void_min_conf", 0.7),
                min_cluster=getattr(opt, "void_min_cluster", 12))
            gaussians.void_target = vtarget
            gaussians.void_weight = vweight
            print(f"[P0] void targets: mean void prob {float(void.mean()):.3f}, "
                  f"detached(>0.5) {100.0 * float((void > 0.5).float().mean()):.1f}%", flush=True)
        else:
            gaussians.void_target = None
            gaussians.void_weight = None
        torch.cuda.empty_cache()
        print(f"[P0] vote mode={mode}: {n_valid}/{vl.shape[0]} Gaussians "
              f"supervised ({100.0 * n_valid / max(1, vl.shape[0]):.1f}%), "
              f"mean winning share {float(vc[vl >= 0].mean()) if n_valid else 0.0:.2f}{extra}",
              flush=True)

    if getattr(opt, "lambda_vote", 0.0) > 0:
        try:
            mode = getattr(opt, "vote_mode", "hard")
            need_dist = mode in ("soft", "confidence", "st_weighted", "st_geom")
            cams = [c for c in scene.getTrainCameras()
                    if getattr(c, "objects", None) is not None]
            refresh_vote_reliability()
            # Camera images/object masks are no longer needed after reliability
            # computation; offload them to CPU so training has full VRAM.
            for c in scene.getTrainCameras() + scene.getTestCameras():
                c.data_device = "cpu"
                c.original_image = c.original_image.cpu()
                if getattr(c, "objects", None) is not None:
                    c.objects = c.objects.cpu()
        except Exception as e:
            print(f"[P0] vote labels unavailable ({e}); continuing without them")
            gaussians.vote_labels = None
            gaussians.vote_conf = None
            gaussians.vote_dist = None
            gaussians.vote_weight = None
            gaussians.void_target = None
            gaussians.void_weight = None
            refresh_vote_reliability = None

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):        
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifer)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()
        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True
        render_pkg = render(viewpoint_cam, gaussians, pipe, background)
        image, viewspace_point_tensor, visibility_filter, radii, objects = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"], render_pkg["render_object"]
        
        if iteration % 100 == 0 : 
            save_tensor_as_png(image, "debug/render.png")
        # Object Loss
        # 2D object loss computed in row chunks: a full (256, 728, 986) float
        # logit volume costs ~0.7 GiB, which matters when sharing a GPU.
        logits = classifier(objects)
        gt_obj = viewpoint_cam.objects.cuda().long()
        loss_obj = 0.0
        row_chunk = 128
        for r0 in range(0, logits.shape[1], row_chunk):
            r1 = min(r0 + row_chunk, logits.shape[1])
            part = cls_criterion(logits[:, r0:r1].unsqueeze(0),
                                 gt_obj[r0:r1].unsqueeze(0)).squeeze().mean()
            loss_obj = loss_obj + part * ((r1 - r0) / logits.shape[1])
        loss_obj = loss_obj / torch.log(torch.tensor(num_classes))

        # P0: direct per-Gaussian CE on the 3D identity features.  This is
        # the term that supervises Gaussians which barely contribute to any
        # rendered pixel (occluded / low-opacity floaters).
        loss_vote = None
        use_void = (getattr(opt, "use_void", False)
                    and getattr(gaussians, "void_target", None) is not None
                    and gaussians.void_target.shape[0] == gaussians._objects_dc.shape[0])
        if use_void:
            # (K+1, N) logits already include the learnable void channel.
            # 2D rendering still uses the first K channels only.
            _logits_ext = classifier(gaussians._objects_dc.permute(2, 0, 1))[:, :, 0].t().contiguous()
            loss_vote = void_weighted_ce(
                _logits_ext, gaussians.void_target, gaussians.void_weight,
                void_ce_scale=getattr(opt, "void_ce_scale", 1.0))
            loss_vote = loss_vote * float(opt.lambda_vote) * float(getattr(opt, "void_lambda", 1.0))
        elif (getattr(opt, "lambda_vote", 0.0) > 0
                and getattr(gaussians, "vote_labels", None) is not None
                and gaussians.vote_labels.shape[0] == gaussians._objects_dc.shape[0]):
            _vl = gaussians.vote_labels
            _valid = _vl >= 0
            _mode = getattr(opt, "vote_mode", "hard")
            if _mode in ("soft", "confidence", "st_weighted", "st_geom") and getattr(gaussians, "vote_dist", None) is not None:
                _dist = gaussians.vote_dist
                _w = gaussians.vote_weight
                _mask = _w > 0
                if bool(_mask.any()):
                    # Chunked (256, B) logits/softmax: avoids a full 256 x N
                    # materialisation when N reaches ~500k Gaussians.
                    idx = torch.nonzero(_mask, as_tuple=False).flatten()
                    ch = 65536
                    num_sum = 0.0
                    den_sum = float(_w[_mask].sum().item())
                    for st in range(0, idx.numel(), ch):
                        sel = idx[st:st + ch]
                        part = gaussians._objects_dc[sel].permute(1, 2, 0).contiguous()[:, :, None]
                        lp = F.log_softmax(classifier(part)[:, :, 0, :][0], dim=0)
                        tgt = _dist[sel].clamp(min=1e-8)
                        tgt = tgt / tgt.sum(dim=1, keepdim=True).clamp(min=1e-8)
                        ce = -(tgt * lp.t()).sum(dim=1)
                        num_sum = num_sum + (_w[sel] * ce).sum()
                    loss_vote = (num_sum / max(den_sum, 1.0)
                                 / torch.log(torch.tensor(float(num_classes))))
                    loss_vote = loss_vote * float(opt.lambda_vote)
            elif bool(_valid.any()):
                # (num_classes, N, 1) -> (num_classes, N)
                _logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))[:, :, 0]
                loss_vote = F.cross_entropy(
                    _logits3d[:, _valid].t().contiguous(), _vl[_valid]) / torch.log(torch.tensor(float(num_classes)))
                loss_vote = loss_vote * float(opt.lambda_vote)

        # Loss
        gt_image = viewpoint_cam.original_image.to("cuda", non_blocking=True)
        if getattr(viewpoint_cam, "objects", None) is not None and not viewpoint_cam.objects.is_cuda:
            viewpoint_cam.objects = viewpoint_cam.objects.to("cuda", non_blocking=True)
        Ll1 = l1_loss(image, gt_image)
        # Free the moved tensors immediately; keeping them on GPU between
        # iterations pins ~2 GiB of VRAM unnecessarily.
        viewpoint_cam.original_image = gt_image.cpu()
        if getattr(viewpoint_cam, "objects", None) is not None:
            viewpoint_cam.objects = viewpoint_cam.objects.cpu()

        loss_obj_3d = None
        if iteration % opt.reg3d_interval == 0:
            # regularize at certain intervals
            # loss_cls_3d only needs sample_size points; subsample before the
            # classifier so we never materialise (num_classes, N) logits.
            n_all = gaussians.get_xyz.shape[0]
            max_pts = min(int(getattr(opt, "reg3d_max_points", 200000)), n_all)
            sub = torch.randperm(n_all, device="cuda")[:max_pts]
            part = gaussians._objects_dc[sub].permute(1, 2, 0).contiguous()[:, :, None]
            logits3d = classifier(part)
            if use_void:
                prob_obj3d = torch.softmax(logits3d, dim=0).squeeze().permute(1, 0)
            else:
                prob_obj3d = torch.softmax(logits3d[:num_classes], dim=0).squeeze().permute(1, 0)
            loss_obj_3d = loss_cls_3d(gaussians.get_xyz[sub].squeeze().detach(), prob_obj3d, opt.reg3d_k, opt.reg3d_lambda_val, opt.reg3d_max_points, opt.reg3d_sample_size)
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image)) + loss_obj + loss_obj_3d
        else:
            loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image)) + loss_obj
        if loss_vote is not None:
            loss = loss + loss_vote

        loss_dist = None
        if (getattr(opt, "lambda_dist", 0.0) > 0
                and getattr(gaussians, "vote_labels", None) is not None
                and gaussians.vote_labels.shape[0] == gaussians._objects_dc.shape[0]):
            _logits3d = classifier(gaussians._objects_dc.permute(2, 0, 1))[:, :, 0]
            _prob3d = torch.softmax(_logits3d.detach(), dim=0).squeeze().permute(1, 0)
            loss_dist = distance_consistency_loss(
                _prob3d, gaussians.get_xyz.detach(), gaussians.vote_labels,
                gaussians.vote_conf, k=getattr(opt, "dist_k", 8),
                lambda_val=float(opt.lambda_dist),
                gated=getattr(opt, "dist_mode", "plain") == "gated")
            loss = loss + loss_dist

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.{7}f}",
                                          "num": f"{gaussians._xyz.shape[0]}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            training_report(iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, (pipe, background), loss_obj_3d, use_wandb)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)
                torch.save(classifier.state_dict(), os.path.join(scene.model_path, "point_cloud/iteration_{}".format(iteration),'classifier.pth'))

            # Densification
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # Refresh reliability on the post-densification point cloud once.
            refresh_iter = int(getattr(opt, "reliability_refresh_iter", -1))
            if refresh_iter > 0 and iteration == refresh_iter and refresh_vote_reliability is not None:
                torch.cuda.empty_cache()
                print(f"[P0] refreshing vote reliability at iter {iteration}", flush=True)
                refresh_vote_reliability()

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)
                cls_optimizer.step()
                cls_optimizer.zero_grad()

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args), use_void=bool(getattr(args, "use_void", False)))))


def training_report(iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, loss_obj_3d, use_wandb):

    if use_wandb:
        if loss_obj_3d:
            wandb.log({"train_loss_patches/l1_loss": Ll1.item(), "train_loss_patches/total_loss": loss.item(), "train_loss_patches/loss_obj_3d": loss_obj_3d.item(), "iter_time": elapsed, "iter": iteration})
        else:
            wandb.log({"train_loss_patches/l1_loss": Ll1.item(), "train_loss_patches/total_loss": loss.item(), "iter_time": elapsed, "iter": iteration})
    
    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if use_wandb:
                        if idx < 5:
                            wandb.log({config['name'] + "_view_{}/render".format(viewpoint.image_name): [wandb.Image(image)]})
                            if iteration == testing_iterations[0]:
                                wandb.log({config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name): [wandb.Image(gt_image)]})
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if use_wandb:
                    wandb.log({config['name'] + "/loss_viewpoint - l1_loss": l1_test, config['name'] + "/loss_viewpoint - psnr": psnr_test})
        if use_wandb:
            wandb.log({"scene/opacity_histogram": scene.gaussians.get_opacity, "total_points": scene.gaussians.get_xyz.shape[0], "iter": iteration})
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[1_000, 2000, 3000, 7_000, 30_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[1_000, 7_000, 30_000, 60_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    # Add an argument for the configuration file
    parser.add_argument("--config_file", type=str, default="config.json", help="Path to the configuration file")
    parser.add_argument("--use_wandb", action='store_true', default=False, help="Use wandb to record loss value")

    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    # Read and parse the configuration file
    try:
        with open(args.config_file, 'r') as file:
            config = json.load(file)
    except FileNotFoundError:
        print(f"Error: Configuration file '{args.config_file}' not found.")
        exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to parse the JSON configuration file: {e}")
        exit(1)

    args.densify_until_iter = config.get("densify_until_iter", 15000)
    args.num_classes = config.get("num_classes", 200)
    args.reg3d_interval = config.get("reg3d_interval", 2)
    args.reg3d_k = config.get("reg3d_k", 5)
    args.reg3d_lambda_val = config.get("reg3d_lambda_val", 2)
    args.reg3d_max_points = config.get("reg3d_max_points", 300000)
    args.reg3d_sample_size = config.get("reg3d_sample_size", 1000)
    # --- P0 knob retained: direct per-Gaussian vote supervision only ---
    args.lambda_vote = config.get("lambda_vote", 1.0)
    args.vote_threshold = config.get("vote_threshold", 0.5)
    args.vote_min_votes = config.get("vote_min_votes", 3)
    args.vote_smooth = config.get("vote_smooth", False)
    args.vote_smooth_k = config.get("vote_smooth_k", 8)
    args.vote_smooth_alpha = config.get("vote_smooth_alpha", 0.5)
    args.vote_mode = config.get("vote_mode", "hard")
    args.low_conf_policy = config.get("low_conf_policy", "skip")
    args.weak_weight = config.get("weak_weight", 0.3)
    args.neutral_weight = config.get("neutral_weight", 0.2)
    args.w_share = config.get("w_share", 1.0)
    args.w_margin = config.get("w_margin", 1.0)
    args.w_boundary = config.get("w_boundary", 1.0)
    args.w_temporal = config.get("w_temporal", 1.0)
    args.w_geometric = config.get("w_geometric", 0.0)
    args.reliability_refresh_iter = config.get("reliability_refresh_iter", -1)
    args.boundary_max_cams = config.get("boundary_max_cams", 32)
    args.geom_dist_thresh = config.get("geom_dist_thresh", 2.5)
    args.geom_dist_scale = config.get("geom_dist_scale", 3.0)
    args.geom_min_conf = config.get("geom_min_conf", 0.7)
    args.geom_min_cluster = config.get("geom_min_cluster", 4)
    args.vote_temperature = config.get("vote_temperature", 1.0)
    args.boundary_radius = config.get("boundary_radius", 3)
    args.use_void = config.get("use_void", False)
    args.void_lambda = config.get("void_lambda", 1.0)
    args.void_body_dist_thresh = config.get("void_body_dist_thresh", 1.5)
    args.void_body_dist_scale = config.get("void_body_dist_scale", 2.0)
    args.void_low_conf = config.get("void_low_conf", True)
    args.void_ce_scale = config.get("void_ce_scale", 1.0)
    args.void_min_conf = config.get("void_min_conf", 0.7)
    args.void_min_cluster = config.get("void_min_cluster", 4)
    args.lambda_dist = config.get("lambda_dist", 0.0)
    args.dist_k = config.get("dist_k", 8)
    args.dist_mode = config.get("dist_mode", "plain")
    
    print("Optimizing " + args.model_path)

    if args.use_wandb:
        wandb.init(project="gaussian-splatting")
        wandb.config.args = args
        wandb.run.name = args.model_path

    # Initialize system state (RNG)
    # safe_state(args.quiet)
    
    # Start GUI server, configure and run training
    args.sh_degree = 0
    # network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from, args.use_wandb)

    # All done
    print("\nTraining complete.")
