#!/usr/bin/env python3
"""Circuit-agnostic PDK gm/Id manifold characterization and reachability bounds.

Subcommands:
  characterize  Run a single ngspice sweep over SKY130 LVT NMOS/PMOS devices and emit a JSON LUT.
  lookup        Map (type, L, gm_id, id_uA) -> (W_total_um, W_finger, m, vgs, vdsat, gm_uS, ro_kohm).
  bounds        Compute empirical device-physics reachability bounds (Vdsat_min, L_req, headroom).
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_LENGTHS = [0.15, 0.25, 0.5, 1.0, 2.0, 4.0]
LMIN_MAP = {"n": 0.15, "p": 0.35}
MODEL_MAP = {
    "n": "sky130_fd_pr__nfet_01v8_lvt",
    "p": "sky130_fd_pr__pfet_01v8_lvt",
}
PARAMS = ("id", "gm", "gds", "vdsat", "vth")


def resolve_ngspice(explicit: str | None) -> str:
    if explicit and Path(explicit).exists():
        return str(Path(explicit).resolve())
    env_ng = os.environ.get("NGSPICE")
    if env_ng and Path(env_ng).exists():
        return str(Path(env_ng).resolve())
    found = shutil.which("ngspice_con") or shutil.which("ngspice")
    if found:
        return found
    raise FileNotFoundError("ngspice executable not found; pass --ngspice or set NGSPICE.")


def resolve_pdk_lib(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit).resolve()
        if not p.exists():
            raise FileNotFoundError(f"PDK library not found: {p}")
        return p
    pdk_root = Path(os.environ.get("PDK_ROOT", Path.home() / ".ciel")).resolve()
    for sub in ("combined", "ngspice"):
        cand = pdk_root / "sky130A" / "libs.tech" / sub / "sky130.lib.spice"
        if cand.exists():
            return cand.resolve()
    raise FileNotFoundError(
        f"sky130.lib.spice not found under {pdk_root}/sky130A; pass --lib or set PDK_ROOT."
    )


def _parse_wrdata(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", errors="replace") as fp:
        header = fp.readline().strip().lower().split()
    data = np.loadtxt(path, skiprows=1, ndmin=2)
    out: dict[str, np.ndarray] = {}
    for idx, col in enumerate(header):
        out[col] = data[:, idx]
    return out


def _build_char_netlist(
    lib_path: Path,
    corner: str,
    vdd: float,
    vds_frac: float,
    w_ref: float,
    lengths: list[float],
    temp: float,
) -> tuple[str, list[tuple[str, str, float, str]]]:
    lib_str = str(lib_path).replace("\\", "/")
    vds_n = round(vdd * vds_frac, 6)
    vds_p = round(vdd * (1.0 - vds_frac), 6)

    lines = [
        "* PDK gm/Id manifold characterization",
        f'.lib "{lib_str}" {corner}',
        f".temp {temp:g}",
        ".options reltol=1e-3 gmin=1e-12 vntol=1e-6 abstol=1e-12",
        f"VDD vdd 0 dc {vdd:g}",
        "VOV ov 0 dc 0.5",
        f"VDN dn 0 dc {vds_n:g}",
        f"VDP dp 0 dc {vds_p:g}",
        "EGP vdd gp ov 0 1.0",
        "",
    ]

    devices: list[tuple[str, str, float, str]] = []
    for typ in ("n", "p"):
        model = MODEL_MAP[typ]
        lmin = LMIN_MAP[typ]
        valid_lengths = sorted({l for l in lengths if l >= lmin - 1e-9})
        for idx, length in enumerate(valid_lengths):
            inst = f"x{typ}{idx}"
            if typ == "n":
                lines.append(f"{inst} dn ov 0 0 {model} W={w_ref:g} L={length:g} nf=1 m=1")
            else:
                lines.append(f"{inst} dp gp vdd vdd {model} W={w_ref:g} L={length:g} nf=1 m=1")
            ng_dev = f"m.{inst}.m{model}"
            devices.append((typ, inst, length, ng_dev))

    save_vecs = [f"@{dev}[{p}]" for _, _, _, dev in devices for p in PARAMS]
    step = 0.025
    start_v = min(0.15, round(vdd * 0.15, 3))
    lines.extend(
        [
            "",
            ".control",
            "set wr_singlescale",
            "set wr_vecnames",
            "option numdgt=7",
            "save " + " ".join(save_vecs),
            f"dc VOV {start_v:g} {vdd:g} {step:g}",
            "wrdata char.txt " + " ".join(save_vecs),
            ".endc",
            ".end",
        ]
    )
    return "\n".join(lines) + "\n", devices


def cmd_characterize(args: argparse.Namespace) -> dict:
    ngspice = resolve_ngspice(args.ngspice)
    lib_path = resolve_pdk_lib(args.lib)
    lengths = [float(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if not lengths:
        lengths = list(DEFAULT_LENGTHS)

    with tempfile.TemporaryDirectory(prefix="pdk_char_") as tmp:
        run_dir = Path(tmp)
        (run_dir / ".spiceinit").write_text(
            "set ngbehavior=hsa\nset ng_nomodcheck\n", encoding="utf-8"
        )
        netlist, devices = _build_char_netlist(
            lib_path, args.corner, args.vdd, args.vds_frac, args.w_ref, lengths, args.temp
        )
        (run_dir / "char.cir").write_text(netlist, encoding="utf-8")
        proc = subprocess.run(
            [ngspice, "-b", "char.cir"],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=args.timeout,
        )
        log = proc.stdout + "\n" + proc.stderr
        errors = [ln for ln in log.splitlines() if re.match(r"^\s*error", ln, re.I)]
        char_file = run_dir / "char.txt"
        if proc.returncode != 0 or errors or not char_file.exists():
            raise RuntimeError(
                f"ngspice characterization failed (rc={proc.returncode}):\n"
                + "\n".join(errors[:10] or log.splitlines()[-15:])
            )

        cols = _parse_wrdata(char_file)
        sweep = cols["v-sweep"]

        tables: dict[str, dict[str, dict]] = {"n": {}, "p": {}}
        for typ, _inst, length, dev in devices:
            id_arr = np.abs(cols[f"@{dev}[id]".lower()])
            gm_arr = np.abs(cols[f"@{dev}[gm]".lower()])
            gds_arr = np.maximum(np.abs(cols[f"@{dev}[gds]".lower()]), 1e-15)
            vdsat_arr = np.abs(cols[f"@{dev}[vdsat]".lower()])
            vth_arr = np.abs(cols[f"@{dev}[vth]".lower()])

            # Keep physically active points where id is measurable (> 1 nA)
            mask = id_arr > 1e-9
            if not np.any(mask):
                continue
            vgs_v = sweep[mask]
            id_v = id_arr[mask]
            gm_v = gm_arr[mask]
            gds_v = gds_arr[mask]
            vdsat_v = vdsat_arr[mask]
            vth_v = vth_arr[mask]

            gm_id = gm_v / id_v
            gm_ro = gm_v / gds_v
            ro_id = id_v / gds_v  # Early-voltage-like product in V: ro = ro_id / Id
            id_per_w = (id_v * 1e6) / args.w_ref  # uA / um

            # Useful summaries for quick sizing / headroom inspection
            def _interp_at_gmid(target_gmid: float, values: np.ndarray) -> float | None:
                order = np.argsort(gm_id)
                x_g = gm_id[order]
                y_v = values[order]
                if target_gmid < x_g[0] or target_gmid > x_g[-1]:
                    return None
                return round(float(np.interp(target_gmid, x_g, y_v)), 4)

            entry = {
                "L_um": length,
                "vgs_V": [round(float(x), 4) for x in vgs_v],
                "id_uA": [round(float(x * 1e6), 6) for x in id_v],
                "id_per_w_uA_per_um": [round(float(x), 6) for x in id_per_w],
                "gm_id_per_V": [round(float(x), 4) for x in gm_id],
                "gm_ro": [round(float(x), 3) for x in gm_ro],
                "ro_id_V": [round(float(x), 4) for x in ro_id],
                "vdsat_V": [round(float(x), 4) for x in vdsat_v],
                "vth_V": [round(float(x), 4) for x in vth_v],
                "summary": {
                    "vth_approx_V": round(float(np.median(vth_v)), 4),
                    "max_gm_ro": round(float(np.max(gm_ro)), 2),
                    "max_ro_id_V": round(float(np.max(ro_id)), 3),
                    "vdsat_min_V": round(float(np.min(vdsat_v)), 4),
                    "vdsat_at_gmid_15": _interp_at_gmid(15.0, vdsat_v),
                    "vdsat_at_gmid_10": _interp_at_gmid(10.0, vdsat_v),
                    "gm_ro_at_gmid_15": _interp_at_gmid(15.0, gm_ro),
                },
            }
            tables[typ][f"{length:g}"] = entry

    lut = {
        "technology": "sky130_lvt",
        "models": MODEL_MAP,
        "lmin_um": LMIN_MAP,
        "vdd_V": args.vdd,
        "vds_frac": args.vds_frac,
        "corner": args.corner,
        "temp_C": args.temp,
        "w_ref_um": args.w_ref,
        "devices": tables,
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lut, indent=2, ensure_ascii=False), encoding="utf-8")
    return lut


def _pick_length_entry(type_map: dict[str, dict], length_um: float) -> tuple[str, dict]:
    if not type_map:
        raise ValueError("LUT has no entries for requested device type.")
    best_key = min(type_map.keys(), key=lambda k: abs(float(k) - length_um))
    return best_key, type_map[best_key]


def _interp_by_gmid(entry: dict, target_gmid: float) -> dict:
    gm_id = np.asarray(entry["gm_id_per_V"], dtype=float)
    order = np.argsort(gm_id)
    x = gm_id[order]
    clipped = float(np.clip(target_gmid, x[0], x[-1]))

    def interp(field: str) -> float:
        y = np.asarray(entry[field], dtype=float)[order]
        return float(np.interp(clipped, x, y))

    return {
        "matched_gm_id_per_V": round(clipped, 3),
        "clamped_to_lut_range": clipped != target_gmid,
        "lut_gm_id_range": [round(float(x[0]), 2), round(float(x[-1]), 2)],
        "vgs_V": interp("vgs_V"),
        "vdsat_V": interp("vdsat_V"),
        "vth_V": interp("vth_V"),
        "id_per_w_uA_per_um": interp("id_per_w_uA_per_um"),
        "gm_ro": interp("gm_ro"),
        "ro_id_V": interp("ro_id_V"),
    }


def _factor_width(w_total: float, max_w_finger: float, min_w: float = 0.42) -> tuple[float, int]:
    if w_total <= max_w_finger:
        return round(max(w_total, min_w), 3), 1
    m = max(1, int(np.ceil(w_total / max_w_finger)))
    w_each = max(w_total / m, min_w)
    return round(w_each, 3), m


def cmd_lookup(args: argparse.Namespace) -> dict:
    lut = json.loads(Path(args.lut).read_text(encoding="utf-8"))
    typ = args.type.lower()
    if typ not in ("n", "p"):
        raise ValueError("--type must be 'n' or 'p'")
    key, entry = _pick_length_entry(lut["devices"][typ], args.L)
    pt = _interp_by_gmid(entry, args.gm_id)
    id_per_w = max(pt["id_per_w_uA_per_um"], 1e-6)
    w_total = max(args.id_uA / id_per_w, 0.42)
    w_finger, m_mult = _factor_width(w_total, args.max_w_finger)

    gm_uS = args.id_uA * pt["matched_gm_id_per_V"]
    ro_kohm = (pt["ro_id_V"] / max(args.id_uA * 1e-6, 1e-12)) / 1e3

    return {
        "type": typ,
        "model": MODEL_MAP[typ],
        "requested_L_um": args.L,
        "lut_L_um": float(key),
        "id_uA": args.id_uA,
        "target_gm_id_per_V": args.gm_id,
        **pt,
        "W_total_um": round(w_total, 3),
        "W_um": w_finger,
        "L_um": float(key),
        "nf": 1,
        "m": m_mult,
        "gm_uS": round(gm_uS, 3),
        "ro_kohm": round(ro_kohm, 2),
        "spice_template": (
            f"XM <d> <g> <s> <b> {MODEL_MAP[typ]} "
            f"W={w_finger:g} L={float(key):g} nf=1 m={m_mult}"
        ),
    }


def cmd_bounds(args: argparse.Namespace) -> dict:
    lut = json.loads(Path(args.lut).read_text(encoding="utf-8"))
    vdd = args.vdd if args.vdd is not None else float(lut["vdd_V"])
    iref_A = max(args.iref_uA * 1e-6, 1e-12)

    device_bounds: dict[str, dict] = {}
    for typ in ("n", "p"):
        entries = sorted(lut["devices"][typ].values(), key=lambda e: e["L_um"])
        per_length = []
        vdsat_mins = []
        l_for_rout = None
        vdsat_at_rout_l = None

        for entry in entries:
            ro_id_arr = np.asarray(entry["ro_id_V"], dtype=float)
            vdsat_arr = np.asarray(entry["vdsat_V"], dtype=float)
            ro_kohm_arr = (ro_id_arr / iref_A) / 1e3
            max_ro_kohm = float(np.max(ro_kohm_arr))
            min_vdsat = float(np.min(vdsat_arr))
            vdsat_mins.append(min_vdsat)

            item = {
                "L_um": entry["L_um"],
                "max_ro_kohm_at_iref": round(max_ro_kohm, 2),
                "min_vdsat_V": round(min_vdsat, 4),
                "max_gm_ro": entry["summary"]["max_gm_ro"],
            }
            if args.rout_kohm is not None:
                ok_mask = ro_kohm_arr >= args.rout_kohm
                if np.any(ok_mask):
                    vdsat_ok = float(np.min(vdsat_arr[ok_mask]))
                    item["meets_rout_kohm"] = True
                    item["min_vdsat_meeting_rout_V"] = round(vdsat_ok, 4)
                    if l_for_rout is None:
                        l_for_rout = entry["L_um"]
                        vdsat_at_rout_l = vdsat_ok
                else:
                    item["meets_rout_kohm"] = False
            per_length.append(item)

        device_bounds[typ] = {
            "global_min_vdsat_V": round(min(vdsat_mins), 4) if vdsat_mins else None,
            "min_L_for_rout_um": l_for_rout,
            "min_vdsat_at_rout_L_V": round(vdsat_at_rout_l, 4) if vdsat_at_rout_l is not None else None,
            "by_length": per_length,
        }

    n_min_vdsat = device_bounds["n"]["global_min_vdsat_V"] or 0.0
    p_min_vdsat = device_bounds["p"]["global_min_vdsat_V"] or 0.0
    # Symmetric rail stack lower bound assuming n_stack/2 NMOS and n_stack/2 PMOS (or all NMOS)
    avg_min_vdsat = 0.5 * (n_min_vdsat + p_min_vdsat)
    worst_stack_min = args.n_stack * max(n_min_vdsat, p_min_vdsat)
    typical_stack_min = args.n_stack * avg_min_vdsat

    return {
        "vdd_V": vdd,
        "iref_uA": args.iref_uA,
        "rout_kohm_req": args.rout_kohm,
        "n_stack": args.n_stack,
        "devices": device_bounds,
        "stack_headroom_bounds": {
            "min_stack_drop_balanced_V": round(typical_stack_min, 4),
            "max_available_swing_or_window_V": round(max(0.0, vdd - typical_stack_min), 4),
            "min_stack_drop_worst_device_V": round(worst_stack_min, 4),
            "note": (
                "Empirical single-device weak-inversion Vdsat lower bounds at TT 27C. "
                "Real circuits in moderate/strong inversion or requiring higher Rout need larger Vdsat."
            ),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SKY130 LVT PDK gm/Id manifold and bounds tool.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_char = sub.add_parser("characterize", help="Run single-session ngspice characterization sweep.")
    p_char.add_argument("--vdd", type=float, default=1.2)
    p_char.add_argument("--corner", default="tt")
    p_char.add_argument("--temp", type=float, default=27.0)
    p_char.add_argument("--w-ref", type=float, default=10.0)
    p_char.add_argument("--vds-frac", type=float, default=0.5)
    p_char.add_argument("--lengths", default="0.15,0.25,0.5,1.0,2.0,4.0")
    p_char.add_argument("--lib", default=None)
    p_char.add_argument("--ngspice", default=None)
    p_char.add_argument("--timeout", type=int, default=90)
    p_char.add_argument("--out", required=True)

    p_look = sub.add_parser("lookup", help="Interpolate W, m, vgs, vdsat, ro from LUT.")
    p_look.add_argument("--lut", required=True)
    p_look.add_argument("--type", required=True, choices=["n", "p"])
    p_look.add_argument("--L", type=float, required=True)
    p_look.add_argument("--gm-id", type=float, required=True)
    p_look.add_argument("--id-uA", type=float, required=True)
    p_look.add_argument("--max-w-finger", type=float, default=20.0)

    p_bnd = sub.add_parser("bounds", help="Compute empirical reachability bounds from LUT.")
    p_bnd.add_argument("--lut", required=True)
    p_bnd.add_argument("--vdd", type=float, default=None)
    p_bnd.add_argument("--iref-uA", type=float, default=20.0)
    p_bnd.add_argument("--rout-kohm", type=float, default=None)
    p_bnd.add_argument("--n-stack", type=int, default=4)

    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "characterize":
        lut = cmd_characterize(args)
        summary = {
            "out": str(Path(args.out).resolve()),
            "vdd_V": lut["vdd_V"],
            "corner": lut["corner"],
            "n_lengths": [float(k) for k in lut["devices"]["n"]],
            "p_lengths": [float(k) for k in lut["devices"]["p"]],
            "n_summary": {k: v["summary"] for k, v in lut["devices"]["n"].items()},
            "p_summary": {k: v["summary"] for k, v in lut["devices"]["p"].items()},
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    elif args.cmd == "lookup":
        print(json.dumps(cmd_lookup(args), indent=2, ensure_ascii=False))
    elif args.cmd == "bounds":
        print(json.dumps(cmd_bounds(args), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
