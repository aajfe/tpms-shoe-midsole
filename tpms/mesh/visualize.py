#!/usr/bin/env python3
"""
TPMS 可视化预览 — 在终端快速查看网格统计

用法:
    python -m tpms.mesh.visualize --manifest data/raw/manifest.json
    python -m tpms.mesh.visualize --stl data/raw/stl/tpms_0001_gyroid_cs2.5_wt0.3.stl
"""

import argparse
import json
import numpy as np
from pathlib import Path

from tpms.io.stl_io import load_stl_numpy, compute_mesh_stats


def plot_ascii_volume_fraction(manifest: list, max_bars: int = 60):
    """在终端绘制体积分数分布条形图"""
    from tpms.implicit_functions import TPMS_DISPLAY_NAMES, TPMS_TYPE

    # 按类型分组
    by_type = {}
    for s in manifest:
        t = s["type"]
        if t not in by_type:
            by_type[t] = []
        by_type[t].append(s["volume_fraction"])

    print("\n📊 各类型体积分数分布:")
    print("-" * 70)

    colors_map = {
        "gyroid": "▓",
        "schwarz_p": "█",
        "schwarz_d": "▒",
        "diamond": "░",
        "primitive": "▔",
    }

    for tpms_type in TPMS_TYPE:
        tname = tpms_type.value
        if tname not in by_type:
            continue
        vfs = np.array(by_type[tname])
        avg = np.mean(vfs)
        count = len(vfs)

        bar_len = int(avg * max_bars)
        bar = colors_map.get(tname, "█") * bar_len
        display = TPMS_DISPLAY_NAMES[tpms_type]
        print(f"  {display:<22} n={count:<4} avg={avg:.3f}  {bar}")

    print()


def plot_property_matrix(manifest: list):
    """绘制 cell_size vs wall_thickness vs volume_fraction 热力图"""
    print("\n🔬 样本统计表 (前 10 个):")
    print(f"{'ID':<6} {'Type':<12} {'cs(mm)':<8} {'wt(mm)':<8} {'VF':<7} {'verts':<7} {'faces':<7}")
    print("-" * 60)
    for s in manifest[:10]:
        print(f"{s['id']:<6} {s['type']:<12} {s['cell_size_mm']:<8.2f} "
              f"{s['wall_thickness_mm']:<8.3f} {s['volume_fraction']:<7.3f} "
              f"{s['num_vertices']:<7} {s['num_faces']:<7}")
    if len(manifest) > 10:
        print(f"  ... and {len(manifest)-10} more samples")


def main():
    parser = argparse.ArgumentParser(description="TPMS 网格可视化工具")
    parser.add_argument("--manifest", type=str, default=None,
                        help="manifest.json 路径")
    parser.add_argument("--stl", type=str, default=None,
                        help="单个 STL 文件路径")
    args = parser.parse_args()

    if args.manifest:
        with open(args.manifest) as f:
            manifest = json.load(f)
        print(f"📁 Loaded manifest: {len(manifest)} samples")
        plot_ascii_volume_fraction(manifest)
        plot_property_matrix(manifest)

    elif args.stl:
        verts, faces = load_stl_numpy(args.stl)
        stats = compute_mesh_stats(verts, faces)
        print(f"\n📐 STL Stats: {Path(args.stl).name}")
        print(f"   顶点数:   {stats['num_vertices']:,}")
        print(f"   面片数:   {stats['num_faces']:,}")
        print(f"   表面积:   {stats['surface_area_mm2']:.2f} mm²")
        print(f"   体积:     {stats['volume_mm3']:.2f} mm³")
        print(f"   边界框:   {stats['bbox_size']}")
    else:
        print("请指定 --manifest 或 --stl 参数")
        print("示例:")
        print("  python -m tpms.mesh.visualize --manifest data/raw/manifest.json")
        print("  python -m tpms.mesh.visualize --stl data/raw/stl/tpms_0000_gyroid.stl")


if __name__ == "__main__":
    main()
