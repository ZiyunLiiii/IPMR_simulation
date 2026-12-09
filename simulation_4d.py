"""Simulation of a 4D cone-beam scan of a plastic cylinder with one still and one moving metal rod.

The phantom is the two-rod phantom of the 3D simulation, extended in time.  A plastic cylinder holds
two metal rods along the rotation axis.  One rod stays still.  The other rod slides in the x-y plane
while the gantry turns.  The scan turns continuously for several rotations, and each view sees the
phantom at its own time.  The sinogram is polychromatic, so it has beam hardening.

Time is measured in rotations.  The scan starts at angle 0, so the time of a view is its angle
divided by 2 pi.

The reconstructions use mbirtorch, because the 4D methods (MACE4DModel and its beam hardening
correction) exist only there.  mbirtorch and mbirjax use the same geometry conventions.
"""
import numpy as np
import torch

import mbirtorch as mt

import utilities
from simulation_common import build_spectral_reference_volume


def create_cone_model_4d(ct_model_config, recon_shape):
    """Returns an mbirtorch ConeBeamModel of a continuous scan of several rotations.

    The angles increase by the same step at every view and are not wrapped to one rotation.
    The model reconstructs a volume of shape ``recon_shape``.
    """
    views_per_rotation = ct_model_config["views_per_rotation"]
    num_views = int(round(views_per_rotation * ct_model_config["num_rotations"]))
    angles = 2 * np.pi * np.arange(num_views) / views_per_rotation
    sino_shape = (num_views, ct_model_config["num_det_rows"], ct_model_config["num_det_channels"])
    ct_model = mt.ConeBeamModel(
        sino_shape,
        angles,
        source_detector_dist=ct_model_config["source_detector_dist"],
        source_iso_dist=ct_model_config["source_iso_dist"],
    )
    ct_model.set_params(
        delta_voxel=ct_model_config["delta_voxel"],
        sharpness=ct_model_config["sharpness"],
        recon_shape=tuple(recon_shape),
    )
    return ct_model


def get_view_times(angles):
    """Returns the time of each view in rotations."""
    return np.asarray(angles, dtype=float) / (2 * np.pi)


def get_moving_rod_centers(times, motion_config):
    """Returns the (x, y) center of the moving rod in mm at each time.

    The rod stays at its start point until ``motion_start_rotation``.  It then moves along a
    straight line with a raised-cosine speed profile, which starts and ends at zero speed.  It
    reaches its end point at ``motion_end_rotation`` and stays there.
    """
    times = np.atleast_1d(np.asarray(times, dtype=float))
    start = np.asarray(motion_config["moving_rod_start"], dtype=float)
    end = np.asarray(motion_config["moving_rod_end"], dtype=float)
    t0 = motion_config["motion_start_rotation"]
    t1 = motion_config["motion_end_rotation"]
    progress = np.clip((times - t0) / (t1 - t0), 0.0, 1.0)
    fraction_moved = 0.5 - 0.5 * np.cos(np.pi * progress)
    return start[None, :] + fraction_moved[:, None] * (end - start)[None, :]


def disk_fraction(nx, ny, delta_voxel, center, radius, supersample):
    """Returns the fraction of each pixel of an (nx, ny) grid that lies inside a disk.

    The grid has the pixel centers of ``utilities.generate_cylinder_rod_phantom``.  Each pixel is
    sampled at ``supersample`` x ``supersample`` points.  With ``supersample`` equal to 1, the
    result is the binary mask of the 3D simulation.
    """
    offsets = ((np.arange(supersample) + 0.5) / supersample - 0.5) * delta_voxel
    x = (np.arange(nx) - nx / 2 + 0.5) * delta_voxel
    y = (np.arange(ny) - ny / 2 + 0.5) * delta_voxel
    xs = (x[:, None] + offsets[None, :]).reshape(-1)
    ys = (y[:, None] + offsets[None, :]).reshape(-1)
    inside = ((xs[:, None] - center[0]) ** 2 + (ys[None, :] - center[1]) ** 2) <= radius ** 2
    return inside.reshape(nx, supersample, ny, supersample).mean(axis=(1, 3)).astype(np.float32)


def check_phantom_geometry(phantom_config, motion_config):
    """Raises ValueError if a rod leaves the plastic cylinder or if the two rods touch."""
    path = get_moving_rod_centers(np.linspace(0.0, 1.0, 101), {
        **motion_config, "motion_start_rotation": 0.0, "motion_end_rotation": 1.0})
    static = np.asarray(phantom_config["static_rod_center"], dtype=float)
    radius = phantom_config["rod_radius"]
    centers = np.vstack([path, static[None, :]])
    if np.max(np.hypot(centers[:, 0], centers[:, 1])) + radius > phantom_config["plastic_radius"]:
        raise ValueError("Both rods must stay inside the plastic cylinder.")
    if np.min(np.hypot(*(path - static[None, :]).T)) <= 2 * radius:
        raise ValueError("The moving rod must not touch the still rod.")


def get_material_fractions(moving_rod_center, phantom_config, delta_voxel):
    """Returns the 2D plastic and metal fraction maps of the phantom with the moving rod at the
    given center.  The phantom is the same in every slice."""
    nx, ny = phantom_config["nx"], phantom_config["ny"]
    supersample = phantom_config["supersample"]
    radius = phantom_config["rod_radius"]
    cylinder = disk_fraction(nx, ny, delta_voxel, (0.0, 0.0), phantom_config["plastic_radius"],
                             supersample)
    metal = (disk_fraction(nx, ny, delta_voxel, phantom_config["static_rod_center"], radius,
                           supersample)
             + disk_fraction(nx, ny, delta_voxel, moving_rod_center, radius, supersample))
    # The rods lie inside the cylinder, so the plastic is the cylinder minus the rods.
    return cylinder - metal, metal


def _sparse_project(model, fraction_2d, num_slices, pixel_indices=None):
    """Returns the projection of a volume that repeats ``fraction_2d`` in every slice.

    Only the pixels in ``pixel_indices`` are projected.  None means the pixels with a nonzero
    fraction.
    """
    if pixel_indices is None:
        pixel_indices = np.flatnonzero(fraction_2d)
    voxel_values = np.repeat(fraction_2d.reshape(-1)[pixel_indices][:, None], num_slices, axis=1)
    sino = model.sparse_forward_project(voxel_values, pixel_indices)
    return sino.detach().cpu().numpy() if isinstance(sino, torch.Tensor) else np.asarray(sino)


def simulate_path_lengths(ct_model, phantom_config, motion_config, device=None):
    """Returns the plastic and metal path lengths of every ray of the moving phantom, in mm.

    The cylinder and the still rod are projected once over all views.  The moving rod is
    projected one view at a time, at the time of that view.  Consecutive views with the same
    rod position share one projection.

    Args:
        ct_model: The mbirtorch ConeBeamModel of the whole scan.
        phantom_config (dict): The phantom settings.
        motion_config (dict): The motion settings.
        device (str, optional): The device that computes the projections, such as 'cuda:0'.
            None lets mbirtorch choose.

    Returns:
        (plastic_path_length, metal_path_length, view_times, moving_rod_centers)
    """
    check_phantom_geometry(phantom_config, motion_config)
    delta_voxel = ct_model.get_params("delta_voxel")
    nx, ny, nz = (int(n) for n in ct_model.get_params("recon_shape"))
    if (nx, ny, nz) != (phantom_config["nx"], phantom_config["ny"], phantom_config["nz"]):
        raise ValueError(f"The model recon shape {(nx, ny, nz)} does not match the phantom.")
    required_params, _, _ = ct_model.get_all_params()
    angles = np.asarray(required_params["angles"])
    num_views = len(angles)
    view_times = get_view_times(angles)
    centers = get_moving_rod_centers(view_times, motion_config)

    model = mt.utilities.copy_ct_model(ct_model)
    if device is not None:
        model.configure_devices(devices=[device])
    radius = phantom_config["rod_radius"]
    supersample = phantom_config["supersample"]
    cylinder = disk_fraction(nx, ny, delta_voxel, (0.0, 0.0), phantom_config["plastic_radius"],
                             supersample)
    static_rod = disk_fraction(nx, ny, delta_voxel, phantom_config["static_rod_center"], radius,
                               supersample)
    cylinder_path = _sparse_project(model, cylinder, nz)
    static_rod_path = _sparse_project(model, static_rod, nz)

    # The moving rod is projected from one fixed set of pixels: every pixel whose center lies
    # within radius + delta_voxel of the path.  This set holds every pixel that the rod touches,
    # and its fixed size lets the projector reuse its compiled kernels.
    x = (np.arange(nx) - nx / 2 + 0.5) * delta_voxel
    y = (np.arange(ny) - ny / 2 + 0.5) * delta_voxel
    start_point, end_point = centers[0], centers[-1]
    segment = end_point - start_point
    length_sq = float(segment @ segment)
    to_start_x = x[:, None] - start_point[0]
    to_start_y = y[None, :] - start_point[1]
    along = np.zeros((nx, ny)) if length_sq == 0 else np.clip(
        (to_start_x * segment[0] + to_start_y * segment[1]) / length_sq, 0.0, 1.0)
    distance = np.hypot(to_start_x - along * segment[0], to_start_y - along * segment[1])
    path_pixels = np.flatnonzero(distance <= radius + delta_voxel)

    # Each group of consecutive views with the same rod position gets one projection.
    moving_rod_path = np.zeros_like(cylinder_path)
    changes = np.flatnonzero(np.any(np.diff(centers, axis=0) != 0, axis=1)) + 1
    starts = np.concatenate([[0], changes])
    stops = np.concatenate([changes, [num_views]])
    for start, stop in zip(starts, stops):
        view_model = mt.utilities.copy_ct_model(model, new_angles=angles[start:stop])
        moving_rod = disk_fraction(nx, ny, delta_voxel, centers[start], radius, supersample)
        moving_rod_path[start:stop] = _sparse_project(view_model, moving_rod, nz, path_pixels)

    metal_path_length = static_rod_path + moving_rod_path
    plastic_path_length = cylinder_path - metal_path_length
    return plastic_path_length, metal_path_length, view_times, centers


def simulate_4d_sinogram(ct_model, phantom_config, motion_config, material_setup, device=None):
    """Returns the polychromatic sinogram of the moving phantom and the time and rod position of
    each view.  The plastic and the metal of ``material_setup`` are those of the 3D simulation."""
    plastic_path, metal_path, view_times, centers = simulate_path_lengths(
        ct_model, phantom_config, motion_config, device=device)
    sino_bh = utilities.generate_polychromatic_sinogram(
        plastic_path_length=plastic_path,
        mu_plastic_interpolation=material_setup["plastic"]["mu_interp"],
        metal_path_lengths=[metal_path],
        metal_mu_interpolations=[material_setup["metals"][0]["mu_interp"]],
        spectrum=material_setup["spectrum"],
    )
    return sino_bh.astype(np.float32), view_times, centers


def build_reference_volumes(times, phantom_config, motion_config, material_setup, delta_voxel):
    """Returns the reference volume at each time, with shape (len(times), nx, ny, nz).

    Each voxel holds the spectrum-weighted attenuation of its materials in 1/mm, as in the
    reference of the 3D simulation.  The reference of a frame is the phantom at the center time
    of the frame.
    """
    centers = get_moving_rod_centers(times, motion_config)
    volumes = np.empty((len(centers), phantom_config["nx"], phantom_config["ny"],
                        phantom_config["nz"]), dtype=np.float32)
    for k, center in enumerate(centers):
        plastic, metal = get_material_fractions(center, phantom_config, delta_voxel)
        reference_2d = build_spectral_reference_volume(
            plastic, [metal], material_setup["plastic"], material_setup["metals"],
            material_setup["spectrum"])
        volumes[k] = reference_2d[:, :, None]
    return volumes
