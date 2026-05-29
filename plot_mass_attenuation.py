from pathlib import Path

import argparse
import re

import matplotlib.pyplot as plt
import numpy as np
import yaml


DEFAULT_YAML_PATH = Path(__file__).resolve().parent / "material_attenuation.yaml"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "mass_attenuation.png"


def load_materials(yaml_path):
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)

    if "materials" not in config:
        raise ValueError(f"{yaml_path} does not contain a top-level 'materials' section.")

    return config["materials"]


def energy_to_keV(energies, unit):
    energies = np.asarray(energies, dtype=float)
    unit = unit.lower()

    if unit == "kev":
        return energies
    if unit == "mev":
        return energies * 1000.0
    if unit == "ev":
        return energies / 1000.0

    raise ValueError(f"Unsupported energy unit: {unit}")


def latex_material_name(name):
    parts = re.findall(r"([A-Z][a-z]*)([0-9]*)", name)
    if not parts:
        return rf"\mathrm{{{name}}}"

    formula = "".join(
        rf"\mathrm{{{element}}}" + (rf"_{{{count}}}" if count else "")
        for element, count in parts
    )
    return formula


def prepare_material_curves(materials, selected_names):
    curves = []

    for name in selected_names:
        if name not in materials:
            available = ", ".join(materials.keys())
            raise KeyError(f"Material '{name}' not found. Available materials: {available}")

        material = materials[name]
        energy_keV = energy_to_keV(material["energies"], material.get("energy_unit", "MeV"))
        mu_over_rho = np.asarray(material["mu_over_rho"], dtype=float)
        density = float(material["density"])

        if energy_keV.shape != mu_over_rho.shape:
            raise ValueError(
                f"Material '{name}' has {energy_keV.size} energies but "
                f"{mu_over_rho.size} attenuation values."
            )

        curves.append(
            {
                "name": name,
                "energy_keV": energy_keV,
                "mu_over_rho": mu_over_rho,
                "mu_linear_cm": density * mu_over_rho,
                "density": density,
            }
        )

    return curves


def plot_attenuation_curves(curves, show=True):
    fig, ax = plt.subplots(figsize=(6, 5))

    for curve in curves:
        material_label = rf"${latex_material_name(curve['name'])}$"
        ax.plot(curve["energy_keV"], curve["mu_over_rho"], marker="o", markersize=3, label=material_label)

    ax.set_title("Mass attenuation coefficient")
    ax.set_ylabel(r"$\mu/\rho$ (cm$^2$/g)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy (keV)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()

    if show:
        plt.show()

    return fig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Load material attenuation YAML and plot mass/linear attenuation curves."
    )
    parser.add_argument(
        "--yaml",
        type=Path,
        default=DEFAULT_YAML_PATH,
        help=f"Path to attenuation YAML. Default: {DEFAULT_YAML_PATH}",
    )
    parser.add_argument(
        "--materials",
        nargs="+",
        default=None,
        help="Material names to plot. Default: all materials in the YAML file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output image path. Default: {DEFAULT_OUTPUT_PATH}",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save the plot without opening an interactive window.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    materials = load_materials(args.yaml)
    selected_names = args.materials or list(materials.keys())
    curves = prepare_material_curves(materials, selected_names)
    plot_attenuation_curves(curves, show=not args.no_show)
    print(f"Saved attenuation plot to {args.output}")


if __name__ == "__main__":
    main()
