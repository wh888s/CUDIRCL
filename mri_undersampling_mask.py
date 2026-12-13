import argparse
import math
from pathlib import Path

import numpy as np


MASK_PROTOCOL = "golden_angle_cartesian_v1"
GOLDEN_ANGLE = math.pi / ((1 + math.sqrt(5)) / 2)


def golden_angle_mask(height, width, acceleration=10., acs_width=7, rotation_deg=0.):
    if min(height, width, acs_width) < 1 or acs_width % 2 != 1 or acs_width > min(height, width):
        raise ValueError("ACS width must be a positive odd number that fits the k-space grid.")
    if not math.isfinite(acceleration) or acceleration < 1 or not math.isfinite(rotation_deg):
        raise ValueError("Use a finite acceleration of at least 1 and a finite rotation.")
    budget = round(height * width / acceleration)
    if budget < acs_width ** 2:
        raise ValueError("The fully sampled ACS exceeds the sample budget; use a smaller ACS or lower acceleration.")

    cy, cx = height // 2, width // 2
    half = acs_width // 2
    acs = np.zeros((height, width), dtype=bool)
    acs[cy - half:cy + half + 1, cx - half:cx + half + 1] = True
    if budget == height * width:
        return np.ones_like(acs), acs

    mask = acs.copy()
    remaining = budget - acs_width ** 2
    rows, cols = np.arange(height), np.arange(width)
    rotation = math.radians(rotation_deg % 180)
    for spoke in range(8 * max(height, width)):
        if not remaining:
            return mask, acs
        angle = (rotation + spoke * GOLDEN_ANGLE) % math.pi
        dy, dx = math.sin(angle), math.cos(angle)
        if abs(dx) >= abs(dy):
            x = cols
            y = cy + np.rint((cols - cx) * dy / dx).astype(int)
            valid = (0 <= y) & (y < height)
        else:
            y = rows
            x = cx + np.rint((rows - cy) * dx / dy).astype(int)
            valid = (0 <= x) & (x < width)
        y, x = y[valid], x[valid]
        new = ~mask[y, x]
        y, x = y[new], x[new]
        if len(y) > remaining:
            selected = np.linspace(0, len(y) - 1, remaining).round().astype(int)
            y, x = y[selected], x[selected]
        mask[y, x] = True
        remaining -= len(y)
    if remaining:
        raise ValueError("The spoke sequence could not reach the requested sample count on this grid.")
    return mask, acs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Generate a retrospective MRI mask on a centered Cartesian grid.")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), required=True)
    parser.add_argument("--acceleration", type=float, default=10.)
    parser.add_argument("--acs-width", type=int, default=7, help="Side length of the centered square ACS.")
    parser.add_argument("--rotation-deg", type=float, default=0., help="Angle of the first full spoke.")
    parser.add_argument("--output", type=Path, required=True, help="Output .npz file for T2 --mask-file.")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".npz":
        parser.error("--output must be an .npz file.")
    mask, acs = golden_angle_mask(*args.shape, args.acceleration, args.acs_width, args.rotation_deg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    actual = mask.size / np.count_nonzero(mask)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, mask=mask, acs_mask=acs, protocol=MASK_PROTOCOL,
                            acceleration=args.acceleration, actual_acceleration=actual,
                            acs_width=args.acs_width, rotation_deg=args.rotation_deg)
    print(f"Saved {args.output} ({mask.shape[0]}x{mask.shape[1]}, R={actual:.6g}).")


if __name__ == "__main__":
    main()
