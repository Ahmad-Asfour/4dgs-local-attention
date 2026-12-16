import argparse
import csv
import json
from pathlib import Path
import shutil
import statistics
import sys
import time
from common import ROOT, EXTERNAL, check_external, Tee
from experiment import (
    LABELS,
    dump,
    check_drive,
    verify_bundle,
    seal_bundle,
    sync_bundle,
    latest_checkpoint,
    archive_incomplete,
    save_torch,
    capture_gaussians,
    restore_gaussians,
    capture_rng,
    restore_rng,
    seed_all,
    environment,
    source_hashes,
)


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summary(stats, variant, iteration, n, args):
    active = [r for r in stats["loss_rows"] if r["iteration"] >= args.warm_up]
    steps = [r for r in stats["step_rows"] if r["iteration"] >= args.warm_up]
    return {
        "variant": variant,
        "iteration": iteration,
        "status": "completed" if iteration == args.iterations else "checkpointed",
        "training_compute_wall_seconds": stats["compute_seconds"],
        "validation_wall_seconds": stats["validation_seconds"],
        "prior_checkpoint_and_backup_wall_seconds": stats["backup_seconds"],
        "timing_note": "compute includes frame transfers, topology/lookups, forward/backward/optimizer and logging; excludes validation/checkpoint I/O",
        "sampled_complete_iteration_ms_median": statistics.median(r["wall_ms"] for r in steps)
        if steps
        else None,
        "peak_train_allocated_bytes": stats["peak_train_bytes"],
        "peak_validation_allocated_bytes": stats["peak_validation_bytes"],
        "final_gaussian_count": n,
        "topology_mutation_calls": stats["topology_events"],
        "local_nonzero_gradient_observed": any(r["local_gradient_l2"] > 0 for r in active),
        "local_output_weights_changed": any(r["local_output_weight_l2"] > 0 for r in active),
        "local_lookup_seconds": stats["lookup_seconds"].get("local", 0.0),
        "context_forward_ms_mean": {
            k: statistics.mean(v) for k, v in stats["context_forward_ms"].items() if v
        },
        "context_forward_scope": "sampled initial forward only; excludes lookup and backward recomputation",
        "sessions": stats["sessions"],
        "supports_training_resume": True,
        "resume_note": "restores complete training state and cached neighborhoods; CUDA kernels may be nondeterministic",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", type=Path, required=True)
    p.add_argument("--variant", choices=list(LABELS), required=True)
    p.add_argument(
        "--stop-after",
        type=int,
        help="Commit a checkpoint and stop; useful for session boundaries and smoke resume test",
    )
    cli = p.parse_args()
    check_external()
    paths = json.loads((cli.suite / "runtime_paths.json").read_text())
    source, backup = Path(paths["source"]), Path(paths["backup"])
    check_drive(backup)
    shared = cli.suite / "shared"
    shared_manifest = verify_bundle(shared)
    recipe = json.loads((shared / "recipe.json").read_text())
    initial_meta = json.loads((shared / "initialization.json").read_text())
    if initial_meta["source_hashes"] != source_hashes():
        raise RuntimeError(
            "Experiment code changed after preparation; restore its source or create a new suite"
        )
    dataset = json.loads((shared / "dataset_manifest.json").read_text())
    # Validate data identity again after a runtime restore, including images.
    from scenes import inspect_scene

    if inspect_scene(source)["dataset_sha256"] != dataset["dataset_sha256"]:
        raise RuntimeError("Dataset changed since shared initialization")
    args = argparse.Namespace(**recipe["train"])
    run, saved = cli.suite / "runs" / LABELS[cli.variant], backup / "runs" / LABELS[cli.variant]
    identity = {"suite": shared_manifest["identity"], "variant": cli.variant}
    run.mkdir(parents=True, exist_ok=True)
    # Restore provenance before skipping a completed parent.
    provenance = run / "provenance"
    if (saved / "provenance/manifest.json").exists() and not (provenance / "manifest.json").exists():
        archive_incomplete(provenance)
        sync_bundle(saved / "provenance", provenance)
    if (provenance / "manifest.json").exists():
        verify_bundle(provenance, identity)
    # Restore only committed immutable snapshots; unfinished copies are ignored.
    remote = latest_checkpoint(saved)
    local = latest_checkpoint(run)
    if remote is not None and (local is None or remote.name > local.name):
        local = run / "checkpoints" / remote.name
        archive_incomplete(local)
        sync_bundle(remote, local)
    if local is not None:
        manifest = verify_bundle(local)
        if manifest["identity"]["experiment"] != identity:
            raise ValueError("Checkpoint belongs to a different experiment")
        sync_bundle(local, saved / "checkpoints" / local.name)
        if manifest["identity"]["iteration"] == args.iterations:
            print("Completed run verified on Drive; TRAINING SKIPPED:", cli.variant)
            return
        if cli.stop_after is not None and manifest["identity"]["iteration"] >= cli.stop_after:
            print("Requested stop iteration already saved:", cli.stop_after)
            return
    if cli.stop_after is not None and not 1 <= cli.stop_after <= args.iterations:
        p.error("--stop-after must lie within the configured training run")
    log = (run / "train.log").open("a", buffering=1)
    sys.stdout, sys.stderr = Tee(sys.stdout, log), Tee(sys.stderr, log)
    sys.path[:0] = [str(ROOT), str(EXTERNAL)]
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.utils.checkpoint import checkpoint
    from scene import GaussianModel, DeformModel
    from gaussian_renderer import render
    from utils.loss_utils import l1_loss
    from utils.general_utils import get_linear_noise_func
    from extensions.context_timeformer import ContextTimeFormer
    from scenes import load_cameras

    if not torch.cuda.is_available() or torch.__version__.split("+")[0] != "2.5.1":
        raise RuntimeError("Use the notebook's CUDA / PyTorch 2.5.1 environment")
    seed_all(recipe["seed"])
    initial = torch.load(shared / "initial_state.pt", map_location="cpu", weights_only=False)
    gaussians = GaussianModel(args.sh_degree)
    deform = DeformModel(args.is_blender, args.is_6dof)
    deform.train_setting(args)
    aux = ContextTimeFormer(
        input_dims=4,
        multires=4,
        nhead=4,
        hidden_dims=36,
        num_layer=args.n_layer,
        variant=cli.variant,
        local_config=recipe["local"],
    ).cuda()
    aux.train_setting(args)
    optimized = {id(p) for g in aux.optimizer.param_groups for p in g["params"]}
    if optimized != {id(p) for p in aux.parameters() if p.requires_grad}:
        raise RuntimeError("Missing auxiliary optimizer parameters")
    train_cameras = load_cameras(source, dataset, "train", args)
    schedule = np.load(shared / "camera_schedule.npy", allow_pickle=False)
    intervals = np.load(shared / "time_intervals.npy", allow_pickle=False)
    noises = np.load(shared / "timestamp_noise.npy", allow_pickle=False)
    background = torch.tensor(
        [1.0, 1.0, 1.0] if args.white_background else [0.0, 0.0, 0.0], device="cuda"
    )
    scale = initial["scene_extent"]
    for name, module in aux.contexts().items():
        module.set_scene_scale(scale)
    stats = {
        "loss_rows": [],
        "step_rows": [],
        "validation_rows": [],
        "compute_seconds": 0.0,
        "validation_seconds": 0.0,
        "backup_seconds": 0.0,
        "peak_train_bytes": 0,
        "peak_validation_bytes": 0,
        "topology_events": 0,
        "lookup_seconds": {},
        "context_forward_ms": {"local": []},
        "sessions": [],
    }
    first = 0
    if local is None:
        restore_gaussians(gaussians, initial["gaussians"], args)
        deform.deform.load_state_dict(initial["deform"])
        deform.optimizer.load_state_dict(initial["deform_optimizer"])
        # strict=False is restricted to new context keys; original keys must match.
        result = aux.load_state_dict(initial["auxiliary"], strict=False)
        if result.unexpected_keys or any(
            not key.startswith("local_context.") for key in result.missing_keys
        ):
            raise RuntimeError("Shared TimeFormer initialization mismatch")
        restore_rng(initial["rng"])
    else:
        state = torch.load(local / "trainer_state.pt", map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("Resume identity mismatch")
        restore_gaussians(gaussians, state["gaussians"], args)
        deform.deform.load_state_dict(state["deform"])
        deform.optimizer.load_state_dict(state["deform_optimizer"])
        aux.load_state_dict(state["auxiliary"], strict=True)
        aux.optimizer.load_state_dict(state["auxiliary_optimizer"])
        aux.restore_caches(state["lookup_caches"], "cuda")
        stats, first = state["stats"], state["iteration"]
        receipt = saved / "backup_receipts" / (local.name + ".json")
        if receipt.is_file():
            stats["backup_seconds"] += json.loads(receipt.read_text())[
                "checkpoint_and_verified_copy_seconds"
            ]
        restore_rng(state["rng"])
        print(
            f"Resuming {cli.variant} after iteration {first}; optimizer, RNG, densification and caches restored"
        )
        del state
    del initial
    env = environment()
    stats["sessions"].append(
        {"start_iteration": first + 1, "environment": env, "start_unix": time.time()}
    )
    provenance = run / "provenance"
    if not (provenance / "manifest.json").exists():
        if (saved / "provenance/manifest.json").exists():
            archive_incomplete(provenance)
            sync_bundle(saved / "provenance", provenance)
        else:
            archive_incomplete(provenance)
            provenance.mkdir()
            dump(provenance / "config.json", {"variant": cli.variant, **recipe})
            dump(
                provenance / "architecture.json",
                {
                    "feature_width": aux.embed_ch,
                    "auxiliary_parameters": sum(p.numel() for p in aux.parameters()),
                    "context_parameters": {
                        k: sum(p.numel() for p in m.parameters()) for k, m in aux.contexts().items()
                    },
                    "initial_state_sha256": initial_meta["model_state_sha256"],
                    "input_ply_sha256": initial_meta["input_ply_sha256"],
                    "camera_schedule_sha256": initial_meta["camera_schedule_sha256"],
                    "base_inference_only": True,
                },
            )
            dump(provenance / "environment.json", env)
            shutil.copy2(shared / "input.ply", provenance / "input.ply")
            seal_bundle(provenance, identity)
    verify_bundle(provenance, identity)
    sync_bundle(provenance, saved / "provenance")
    for name in ("densification_postfix", "prune_points"):
        original = getattr(gaussians, name)

        def changed(*a, _original=original, _name=name, **kw):
            value = _original(*a, **kw)
            aux.invalidate(_name)
            stats["topology_events"] += 1
            return value

        setattr(gaussians, name, changed)

    def deformation(xyz, timestamps):
        if recipe["runtime"]["deformation_activation_checkpointing"] and torch.is_grad_enabled():
            return checkpoint(deform.deform, xyz, timestamps, use_reentrant=False)
        return deform.step(xyz, timestamps)

    smooth = get_linear_noise_func(lr_init=0.1, lr_final=1e-15, lr_delay_mult=0.01, max_steps=20000)
    segment_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()

    def end_compute_segment():
        nonlocal segment_start
        torch.cuda.synchronize()
        stats["compute_seconds"] += time.perf_counter() - segment_start

    def write_checkpoint(iteration):
        nonlocal segment_start
        started = time.perf_counter()
        folder = run / "checkpoints" / f"iteration_{iteration:08d}"
        archive_incomplete(folder)
        folder.mkdir(parents=True)
        for key, cache in aux.caches().items():
            stats["lookup_seconds"][key] = cache.total_build_seconds
        gaussians.save_ply(str(folder / "point_cloud.ply"))
        save_torch(folder / "deform.pth", deform.deform.state_dict())
        dump(
            folder / "model.json",
            dict(
                branch=cli.variant,
                iteration=iteration,
                dynamic=False,
                points_initial=initial_meta["point_count"],
                smoke=recipe["purpose"] == "smoke_only",
                suite_id=identity["suite"],
            ),
        )
        state = {
            "schema": 1,
            "identity": identity,
            "iteration": iteration,
            "phase": "after_iteration_before_next_forward",
            "gaussians": capture_gaussians(gaussians),
            "deform": deform.deform.state_dict(),
            "deform_optimizer": deform.optimizer.state_dict(),
            "auxiliary": aux.state_dict(),
            "auxiliary_optimizer": aux.optimizer.state_dict(),
            "lookup_caches": aux.capture_caches(),
            "rng": capture_rng(),
            "stats": stats,
        }
        save_torch(folder / "trainer_state.pt", state)
        dump(
            folder / "training_summary.json",
            summary(stats, cli.variant, iteration, len(gaussians.get_xyz), args),
        )
        write_csv(folder / "training.csv", stats["loss_rows"])
        write_csv(folder / "iteration_times.csv", stats["step_rows"])
        write_csv(folder / "validation.csv", stats["validation_rows"])
        seal_bundle(folder, {"experiment": identity, "iteration": iteration})
        sync_bundle(folder, saved / "checkpoints" / folder.name)
        elapsed = time.perf_counter() - started
        stats["backup_seconds"] += elapsed
        receipt = run / "backup_receipts" / (folder.name + ".json")
        dump(receipt, {"iteration": iteration, "checkpoint_and_verified_copy_seconds": elapsed})
        # The receipt lives outside immutable bundle; it never determines resume.
        from experiment import copy_verified

        copy_verified(receipt, saved / "backup_receipts" / receipt.name)
        print(
            f"VERIFIED ON DRIVE: {cli.variant}, iteration {iteration}: {saved / 'checkpoints' / folder.name}",
            flush=True,
        )
        segment_start = time.perf_counter()

    try:
        with sdpa_kernel(SDPBackend.MATH):
            for iteration in range(first + 1, args.iterations + 1):
                sampled = iteration % recipe["runtime"]["profile_every"] == 0
                if sampled:
                    torch.cuda.synchronize()
                    step_start = time.perf_counter()
                if iteration % 1000 == 0:
                    gaussians.oneupSHdegree()
                cameras = [train_cameras[int(i)] for i in schedule[iteration - 1]]
                for camera in cameras:
                    camera.load2device("cuda")
                xyz = gaussians.get_xyz
                tokens = torch.stack(
                    [torch.cat([xyz, (2 * c.fid - 1).expand(len(xyz), 1)], dim=1) for c in cameras]
                )
                aux.iteration = iteration
                offsets = aux(tokens)
                images, aux_images, truths = [], [], []
                for index, camera in enumerate(cameras):
                    timestamps = camera.fid.unsqueeze(0).expand(len(xyz), -1)
                    if iteration < args.warm_up:
                        changes_aux = changes_base = (0.0, 0.0, 0.0)
                    else:
                        amplitude = float(intervals[iteration - 1]) * smooth(iteration)
                        noise = noises[iteration - 1, index]
                        changes_aux = deformation(
                            xyz.detach() + offsets[index], timestamps + float(noise[0]) * amplitude
                        )
                        changes_base = deformation(
                            xyz.detach(), timestamps + float(noise[1]) * amplitude
                        )
                    aux_pkg = render(camera, gaussians, args, background, *changes_aux, args.is_6dof)
                    base_pkg = render(camera, gaussians, args, background, *changes_base, args.is_6dof)
                    aux_images.append(aux_pkg["render"])
                    images.append(base_pkg["render"])
                    truths.append(camera.original_image[:3])
                image, image_aux, truth = (
                    torch.stack(images),
                    torch.stack(aux_images),
                    torch.stack(truths),
                )
                base_loss, aux_loss = l1_loss(image, truth), l1_loss(image_aux, truth)
                offset_loss = offsets.abs().mean()
                loss = (
                    base_loss
                    + args.weight_t * aux_loss
                    + args.weight_reg * (offset_loss if iteration >= args.warm_up else 0.0)
                )
                loss.backward()
                with torch.no_grad():
                    stats["peak_train_bytes"] = max(
                        stats["peak_train_bytes"], torch.cuda.max_memory_allocated()
                    )
                    if iteration % 10 == 0:
                        row = {
                            "iteration": iteration,
                            "compute_seconds": stats["compute_seconds"]
                            + time.perf_counter()
                            - segment_start,
                            "base_l1": float(base_loss),
                            "aux_l1": float(aux_loss),
                            "offset_mean_abs": float(offset_loss),
                            "total_loss": float(loss),
                            "gaussians": len(xyz),
                        }
                        for name in ("local",):
                            module = aux.contexts().get(name)
                            gradients = (
                                []
                                if module is None
                                else [
                                    p.grad.detach().square().sum()
                                    for p in module.parameters()
                                    if p.grad is not None
                                ]
                            )
                            row[name + "_gradient_l2"] = (
                                float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
                            )
                            row[name + "_output_weight_l2"] = (
                                float(module.output.weight.norm()) if module else 0.0
                            )
                            row[name + "_context_ratio"] = aux.last_stats.get(name, {}).get(
                                "ratio", 0.0
                            )
                        if not all(np.isfinite(v) for v in row.values()):
                            raise FloatingPointError(f"Non-finite training statistics at {iteration}")
                        stats["loss_rows"].append(row)
                    # Match upstream: densification statistics use the last BASE camera.
                    visible, radii = base_pkg["visibility_filter"], base_pkg["radii"]
                    gaussians.max_radii2D[visible] = torch.max(
                        gaussians.max_radii2D[visible], radii[visible]
                    )
                    if iteration < args.densify_until_iter:
                        gaussians.add_densification_stats(base_pkg["viewspace_points_densify"], visible)
                        if (
                            iteration > args.densify_from_iter
                            and iteration % args.densification_interval == 0
                        ):
                            threshold = 20 if iteration > args.opacity_reset_interval else None
                            gaussians.densify_and_prune(
                                args.densify_grad_threshold, 0.005, scale, threshold
                            )
                    if iteration < args.iterations:
                        gaussians.optimizer.step()
                        gaussians.update_learning_rate(iteration)
                        deform.optimizer.step()
                        gaussians.optimizer.zero_grad(set_to_none=True)
                        deform.optimizer.zero_grad()
                        deform.update_learning_rate(iteration)
                        aux.optimizer.step()
                        aux.optimizer.zero_grad()
                        aux.update_learning_rate(iteration)
                    for camera in cameras:
                        camera.load2device("cpu")
                    stats["peak_train_bytes"] = max(
                        stats["peak_train_bytes"], torch.cuda.max_memory_allocated()
                    )
                    if sampled:
                        torch.cuda.synchronize()
                        stats["step_rows"].append(
                            {
                                "iteration": iteration,
                                "wall_ms": (time.perf_counter() - step_start) * 1000,
                                "gaussians": len(gaussians.get_xyz),
                            }
                        )
                    for name, pair in aux.forward_events.items():
                        pair[1].synchronize()
                        stats["context_forward_ms"][name].append(pair[0].elapsed_time(pair[1]))
                    for cache in aux.caches().values():
                        cache.events.clear()
                    if iteration % 100 == 0 or iteration == args.iterations:
                        print(
                            f"{cli.variant} {iteration}/{args.iterations}: loss={float(loss):.6f}, N={len(gaussians.get_xyz)}",
                            flush=True,
                        )
                # Release batch graphs BEFORE validation/checkpointing/next forward.
                del (
                    tokens,
                    offsets,
                    images,
                    aux_images,
                    truths,
                    image,
                    image_aux,
                    truth,
                    loss,
                    base_loss,
                    aux_loss,
                    offset_loss,
                )
                del aux_pkg, base_pkg, changes_aux, changes_base, xyz
                if iteration in recipe["checkpoint_iterations"] or iteration == cli.stop_after:
                    end_compute_segment()
                    write_checkpoint(iteration)
                if iteration == cli.stop_after:
                    print(
                        "Stopped at requested saved iteration; rerunning this cell resumes automatically."
                    )
                    return
    except BaseException as error:
        dump(
            run / "interruption.json",
            {
                "error": repr(error),
                "last_committed_checkpoint": str(latest_checkpoint(run)),
                "instruction": "Rerun the same notebook settings to resume the last verified checkpoint",
            },
        )
        raise
    print("Completed and backed up:", cli.variant)


if __name__ == "__main__":
    main()
