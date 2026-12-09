# IPMR_simulation
This repo contains the metal-artifact simulation data generation and reconstruction

## Environment setup

This repo has been exercised with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Examples:

```bash
python run_single_metal_conebeam.py
python run_two_metal_conebeam.py
```

`run_single_metal.py` currently supports `PHANTOM_NAME = "two_rods"` or `PHANTOM_NAME = "ring_rods"`.
`run_two_metal.py` currently supports `PHANTOM_NAME = "six_rods"`.

Each run script exposes editable config dictionaries near the top:
`MATERIAL_CONFIG`, `PHANTOM_CONFIG`, `CT_MODEL_CONFIG`, `RECON_CONFIG`, and `OUTPUT_CONFIG`.

## 4D simulation

`run_two_rods_4d.py` simulates a 4D cone-beam scan of the two-rod phantom and reconstructs it with
4D MACE, with and without the plastic-metal beam hardening correction.  The materials, the
spectrum and the geometry are those of `run_single_metal_conebeam.py`.  The scan turns for four
rotations.  One rod stays still.  The other rod moves 4 mm during the second and third rotations,
and each view sees the phantom at its own time.  `simulation_4d.py` holds the simulation code.

The 4D script uses mbirtorch in place of mbirjax, because the 4D beam hardening correction
(`MACE4DModel.recon_plastic_metal`) exists only in mbirtorch, on branch `4dbhc`.  It needs
mbirtorch, spekpy and PyYAML, and it does not need mbirjax.

```bash
pip install "mbirtorch @ git+https://github.com/cabouman/mbirtorch.git@4dbhc"
python run_two_rods_4d.py --save_dir two_rods_4d
python run_two_rods_4d.py --save_dir two_rods_4d_smoke --smoke
```

The script writes the sinogram (`sino_bh.npy`), the reference of each frame (`gdt_4d.npy`), FDK of
each frame (`fdk_4d.npy`), and three 4D MACE reconstructions: `mace_base.npy` from FDK, and
`mace_control.npy` and `mace_bhc.npy` from `mace_base`, without and with the correction.  The
reference of a frame is the phantom at the center time of the frame.  `info.json` lists the
settings and the still frames, and `scan.npz` holds the time and the rod position of each view.
The full-size run needs a GPU.
