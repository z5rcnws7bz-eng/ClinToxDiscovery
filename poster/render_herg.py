"""
Render the hERG (KCNH2) potassium channel for the poster's future-work panel.

Source structure: RCSB PDB 5VA2 - cryo-EM structure of the open human
ether-a-go-go-related K+ channel, Wang W. & MacKinnon R., Cell 2017,
169:422-430. Resolution 3.8 A. This is an EXPERIMENTALLY DETERMINED
structure, not a prediction.

Draws a smoothed C-alpha backbone trace of the homotetramer, one colour per
subunit, with the K+ selectivity filter region marked.

Usage:
    ~/miniforge3/envs/clintox/bin/python3 poster/render_herg.py <path-to-5va2.cif> <out.png>
"""

import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def read_ca(cif_path):
    """Parse C-alpha atoms per chain from an mmCIF atom_site loop."""
    chains = {}
    with open(cif_path) as fh:
        lines = fh.readlines()

    # locate the atom_site loop and its column order
    headers, start = [], None
    for i, ln in enumerate(lines):
        if ln.startswith("_atom_site."):
            headers.append(ln.strip().split(".")[1])
            start = i + 1
        elif headers and not ln.startswith("_atom_site."):
            break

    idx = {h: n for n, h in enumerate(headers)}
    need = ["group_PDB", "label_atom_id", "Cartn_x", "Cartn_y", "Cartn_z",
            "auth_asym_id", "auth_seq_id"]
    for k in need:
        if k not in idx:
            raise SystemExit(f"mmCIF missing column {k}")

    for ln in lines[start:]:
        if ln.startswith("#"):
            break
        f = ln.split()
        if len(f) < len(headers):
            continue
        if f[idx["group_PDB"]] != "ATOM":
            continue
        if f[idx["label_atom_id"]] != "CA":
            continue
        ch = f[idx["auth_asym_id"]]
        chains.setdefault(ch, []).append((
            int(f[idx["auth_seq_id"]]),
            float(f[idx["Cartn_x"]]),
            float(f[idx["Cartn_y"]]),
            float(f[idx["Cartn_z"]]),
        ))

    out = {}
    for ch, rows in chains.items():
        rows.sort(key=lambda r: r[0])
        out[ch] = (np.array([r[0] for r in rows]),
                   np.array([[r[1], r[2], r[3]] for r in rows]))
    return out


def smooth(xyz, passes=3):
    """Simple running-average smoothing so the trace reads as a ribbon."""
    p = xyz.copy()
    for _ in range(passes):
        q = p.copy()
        q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4.0
        p = q
    return p


def c4_axis(chains):
    """
    Recover the channel's four-fold axis from the assembly: find the rotation
    mapping one subunit onto the next (Kabsch), then take its rotation axis.
    Returns a unit vector, or None if it cannot be determined.
    """
    keys = sorted(chains)
    if len(keys) < 2:
        return None
    (s0, p0), (s1, p1) = chains[keys[0]], chains[keys[1]]
    common = np.intersect1d(s0, s1)
    if len(common) < 20:
        return None
    a = p0[np.isin(s0, common)]
    b = p1[np.isin(s1, common)]
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)

    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T

    # rotation axis = eigenvector with eigenvalue +1
    w, v = np.linalg.eig(rot)
    k = np.argmin(np.abs(w - 1.0))
    ax = np.real(v[:, k])
    n = np.linalg.norm(ax)
    return ax / n if n > 1e-8 else None


def upright(axis):
    """Rotation matrix taking `axis` onto +z."""
    if axis is None:
        return np.eye(3)
    a = axis / np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s = np.linalg.norm(v)
    if s < 1e-8:
        return np.eye(3) if a[2] > 0 else np.diag([1.0, -1.0, -1.0])
    cth = float(np.dot(a, z))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - cth) / (s ** 2))


def main():
    cif, out = sys.argv[1], sys.argv[2]
    chains = read_ca(cif)
    if not chains:
        raise SystemExit("no CA atoms parsed")

    # stand the channel upright on its four-fold (pore) axis
    rot = upright(c4_axis(chains))
    chains = {k: (s, p @ rot.T) for k, (s, p) in chains.items()}

    # centre on the whole assembly
    allxyz = np.vstack([v[1] for v in chains.values()])
    centre = allxyz.mean(axis=0)

    # subunit colours - distinct but muted, to sit beside a cherry/grey poster
    colours = ["#9D2235", "#2E5E8E", "#4E8A5B", "#B8862B",
               "#6F4A8E", "#2F7F8F", "#A0522D", "#555B66"]

    # view rotation: spin about the pore axis, then tilt slightly
    azim, elev = np.deg2rad(28.0), np.deg2rad(7.0)
    rz = np.array([[np.cos(azim), -np.sin(azim), 0],
                   [np.sin(azim), np.cos(azim), 0],
                   [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0],
                   [0, np.cos(elev), -np.sin(elev)],
                   [0, np.sin(elev), np.cos(elev)]])
    view = rx @ rz

    # selectivity-filter signature in hERG: S624-V625-G626-F627-G628
    filt_lo, filt_hi = 624, 628

    segments = []      # (depth, x0,y0, x1,y1, colour)
    filt_pts = []

    for n, (ch, (seq, xyz)) in enumerate(sorted(chains.items())):
        p = smooth(xyz - centre, passes=4) @ view.T
        col = colours[n % len(colours)]
        for i in range(len(p) - 1):
            # break the trace across chain gaps rather than drawing through them
            if seq[i + 1] - seq[i] > 1:
                continue
            d = 0.5 * (p[i, 1] + p[i + 1, 1])     # depth along the view axis
            segments.append((d, p[i, 0], p[i, 2], p[i + 1, 0], p[i + 1, 2], col))

        m = (seq >= filt_lo) & (seq <= filt_hi)
        if m.any():
            filt_pts.append(p[m])

    # painter's algorithm: far segments first, pale and thin; near ones
    # saturated and thick. This is what makes the trace read as a 3-D object.
    depths = np.array([s[0] for s in segments])
    lo, hi = depths.min(), depths.max()
    span = max(hi - lo, 1e-6)

    fig, ax = plt.subplots(figsize=(7.4, 7.6), dpi=240)

    for d, x0, y0, x1, y1, col in sorted(segments, key=lambda s: s[0]):
        t = (d - lo) / span                        # 0 = far, 1 = near
        rgb = np.array(matplotlib.colors.to_rgb(col))
        shade = rgb * (0.45 + 0.55 * t) + (1 - (0.45 + 0.55 * t)) * 1.0
        ax.plot([x0, x1], [y0, y1],
                color=shade, lw=1.1 + 2.6 * t,
                solid_capstyle="round", zorder=1 + t)

    if filt_pts:
        fp = np.vstack(filt_pts)
        ax.scatter(fp[:, 0], fp[:, 2], s=30, color="#111111",
                   zorder=50, linewidths=0)

    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.patch.set_facecolor("white")
    fig.savefig(out, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    print(f"wrote {out}  chains={sorted(chains)}  "
          f"segments={len(segments)}  "
          f"filter atoms={0 if not filt_pts else len(np.vstack(filt_pts))}")


if __name__ == "__main__":
    main()
