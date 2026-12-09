"""Runs the 4D two-rod simulation and reconstructs it with 4D MACE, with and without the plastic-metal
beam hardening correction.

The phantom, the materials, the spectrum and the geometry are those of run_single_metal_conebeam.py.
The scan turns for several rotations.  One rod stays still, and the other rod moves during the
middle rotations.  The script writes the sinogram, the reference volume of each frame, and four
reconstructions of every frame to ``--save_dir``:

- fdk_4d.npy: FDK of each frame on its own.
- mace_base.npy: 4D MACE from the FDK frames.
- mace_control.npy: 4D MACE from mace_base, with no correction.
- mace_bhc.npy: 4D MACE from mace_base, after the beam hardening correction of each frame.

mace_control and mace_bhc run the same number of iterations from the same start, so they differ
only in the correction.

Usage:
    python run_two_rods_4d.py --save_dir two_rods_4d
    python run_two_rods_4d.py --save_dir two_rods_4d_smoke --smoke
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import mbirtorch as mt

import simulation_4d
from simulation_common import load_material_setup


MATERIAL_CONFIG = {
    "plastic_name": "C2H4",
    "metal_names": ["Al"],
    "tube_voltage": 90,
    "filter_material": "Al",
}

PHANTOM_CONFIG = {
    "phantom_name": "two_rods_4d",
    "nx": 256,
    "ny": 256,
    "nz": 256,
    "plastic_radius": 20.0,
    "rod_radius": 2.5,
    "static_rod_center": (-6.0, 0.0),
    # Each pixel is sampled at supersample x supersample points, so a moving rod changes the
    # phantom smoothly.  The value 1 gives the binary masks of the 3D simulation.
    "supersample": 4,
}

MOTION_CONFIG = {
    "moving_rod_start": (6.0, -2.0),
    "moving_rod_end": (6.0, 2.0),
    "motion_start_rotation": 1.0,
    "motion_end_rotation": 3.0,
}

CT_MODEL_CONFIG = {
    "views_per_rotation": 360,
    "num_rotations": 4,
    "num_det_rows": 256,
    "num_det_channels": 256,
    "source_detector_dist": 1024,
    "source_iso_dist": 512,
    "delta_voxel": 0.2,
    "sharpness": 1.0,
}

MACE_CONFIG = {
    "frames_per_rotation": 6,
    "frame_overlap_factor": 2.0,
    "mace_prior_weight": 0.5,
    "rho_mann": 0.5,
    "prox_num_iterations": 3,
    "dejitter": True,
    "max_iterations": 10,
    "seed": 0,
}

RECON_CONFIG = {
    "weight_type": "transmission_root",
    "num_BH_iterations": 1,
    "num_constraint_update_iter": 15,
    "num_metal": 1,
    "order": 3,
    "alpha": 1,
    "beta": 0.002,
    "gamma": 0.1,
}

# The smoke test keeps the field of view and the scan, with coarser voxels, fewer views and one
# iteration.
SMOKE_CONFIG = {
    "nx": 64,
    "delta_voxel": 0.8,
    "views_per_rotation": 72,
    "max_iterations": 1,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--save_dir", default=PHANTOM_CONFIG["phantom_name"])
    parser.add_argument("--smoke", action="store_true", help="Run the small smoke test.")
    parser.add_argument("--device", default=None,
                        help="The device of the simulation projections.  Defaults to cuda:0 when "
                             "there is a GPU, else cpu.")
    args = parser.parse_args()

    phantom_config = dict(PHANTOM_CONFIG)
    ct_model_config = dict(CT_MODEL_CONFIG)
    mace_config = dict(MACE_CONFIG)
    if args.smoke:
        for key in ("nx", "ny", "nz"):
            phantom_config[key] = SMOKE_CONFIG["nx"]
        ct_model_config["delta_voxel"] = SMOKE_CONFIG["delta_voxel"]
        ct_model_config["views_per_rotation"] = SMOKE_CONFIG["views_per_rotation"]
        mace_config["max_iterations"] = SMOKE_CONFIG["max_iterations"]
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    t0 = time.time()
    timings = {}

    def log(message):
        print(f"[{time.time() - t0:8.1f} s] {message}", flush=True)

    material_setup = load_material_setup(
        MATERIAL_CONFIG["plastic_name"],
        MATERIAL_CONFIG["metal_names"],
        MATERIAL_CONFIG["tube_voltage"],
        MATERIAL_CONFIG["filter_material"],
    )
    ct_model = simulation_4d.create_cone_model_4d(
        ct_model_config, (phantom_config["nx"], phantom_config["ny"], phantom_config["nz"]))
    delta_voxel = ct_model_config["delta_voxel"]

    sino_bh, view_times, rod_centers = simulation_4d.simulate_4d_sinogram(
        ct_model, phantom_config, MOTION_CONFIG, material_setup, device=device)
    timings["simulation"] = time.time() - t0
    log(f"sinogram {sino_bh.shape}, max {sino_bh.max():.3f}")
    np.save(os.path.join(args.save_dir, "sino_bh.npy"), sino_bh)

    mace = mt.MACE4DModel(ct_model, frames_per_rotation=mace_config["frames_per_rotation"],
                          frame_overlap_factor=mace_config["frame_overlap_factor"])
    mace.set_params(mace_prior_weight=mace_config["mace_prior_weight"],
                    rho_mann=mace_config["rho_mann"],
                    prox_num_iterations=mace_config["prox_num_iterations"],
                    dejitter=mace_config["dejitter"], verbose=1)

    # The reference of a frame is the phantom at the center time of the frame.
    frame_times = np.array([view_times[s].mean() for s in mace.view_slices])
    still_frames = [k for k, s in enumerate(mace.view_slices)
                    if np.all(rod_centers[s] == rod_centers[s][0])]
    reference_4d = simulation_4d.build_reference_volumes(
        frame_times, phantom_config, MOTION_CONFIG, material_setup, delta_voxel)
    np.save(os.path.join(args.save_dir, "gdt_4d.npy"), reference_4d)
    log(f"{mace.num_frames} frames, still frames {still_frames}")

    t = time.time()
    fdk_4d = np.stack([model.recon_fdk(sino_bh[s])
                       for model, s in zip(mace.model_list, mace.view_slices)])
    np.save(os.path.join(args.save_dir, "fdk_4d.npy"), fdk_4d)
    timings["fdk"] = time.time() - t
    log("FDK of each frame done")

    weights = mt.gen_weights(sino_bh, weight_type=RECON_CONFIG["weight_type"])
    recon_args = dict(max_iterations=mace_config["max_iterations"], stop_threshold_change_pct=0,
                      seed=mace_config["seed"])

    t = time.time()
    mace_base, _ = mace.recon(sino_bh, weights=weights,
                              log_dir=os.path.join(args.save_dir, "logs", "base"), **recon_args)
    np.save(os.path.join(args.save_dir, "mace_base.npy"), mace_base)
    timings["mace_base"] = time.time() - t
    log("4D MACE base done")

    t = time.time()
    mace_control, _ = mace.recon(sino_bh, weights=weights, init_recon=mace_base,
                                 log_dir=os.path.join(args.save_dir, "logs", "control"),
                                 **recon_args)
    np.save(os.path.join(args.save_dir, "mace_control.npy"), mace_control)
    timings["mace_control"] = time.time() - t
    log("4D MACE control done")

    t = time.time()
    mace_bhc, _ = mace.recon_plastic_metal(
        sino_bh, weights, num_BH_iterations=RECON_CONFIG["num_BH_iterations"],
        num_constraint_update_iter=RECON_CONFIG["num_constraint_update_iter"],
        num_metal=RECON_CONFIG["num_metal"], order=RECON_CONFIG["order"],
        alpha=RECON_CONFIG["alpha"], beta=RECON_CONFIG["beta"], gamma=RECON_CONFIG["gamma"],
        init_recon=mace_base, log_dir=os.path.join(args.save_dir, "logs", "bhc"), **recon_args)
    np.save(os.path.join(args.save_dir, "mace_bhc.npy"), mace_bhc)
    timings["mace_bhc"] = time.time() - t
    log("4D MACE with beam hardening correction done")

    np.savez(os.path.join(args.save_dir, "scan.npz"), view_times=view_times,
             rod_centers=rod_centers, frame_times=frame_times,
             view_slices=np.array([[s.start, s.stop] for s in mace.view_slices]))
    info = {
        "smoke": args.smoke,
        "material_config": MATERIAL_CONFIG,
        "phantom_config": phantom_config,
        "motion_config": MOTION_CONFIG,
        "ct_model_config": ct_model_config,
        "mace_config": mace_config,
        "recon_config": RECON_CONFIG,
        "mean_energy_keV": float(material_setup["mean_E"]),
        "num_frames": mace.num_frames,
        "still_frames": still_frames,
        "frame_times_rotations": frame_times.tolist(),
        "moving_rod_center_at_frame_times": simulation_4d.get_moving_rod_centers(
            frame_times, MOTION_CONFIG).tolist(),
        "seconds": timings,
        "mbirtorch": os.path.dirname(mt.__file__),
    }
    with open(os.path.join(args.save_dir, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    log(f"wrote {args.save_dir}")


if __name__ == "__main__":
    main()
