#!/usr/bin/env python3
"""
TPMS 鞋底点阵批量生成脚本

功能:
1. Latin Hypercube Sampling 在 (cell_size, wall_thickness, type) 参数空间采样
2. 为每个样本生成 STL 文件
3. 同时生成一个 JSON 标签文件（供 FEM 仿真用）

用法:
    python tpms/generators/batch_generate.py \
        --output-dir data/raw/stl \
        --n-samples 200 \
        --cell-size-range 1.5 4.0 \
        --wall-range 0.15 0.6 \
        --num-cells 3 3 3

依赖:
    pip install numpy scipy scikit-image pyyaml tqdm
"""

import argparse
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
from scipy.stats import qmc
import yaml
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tpms.implicit_functions import TPMS_TYPE, TPMS_DISPLAY_NAMES
from tpms.mesh.mesh_generator import TPMSMeshGenerator
from tpms.io.stl_io import save_stl_numpy, compute_mesh_stats


# ──────────────────────────────────────────────────────────────
# 参数范围（鞋底应用：中等孔隙率，支撑性）
# ──────────────────────────────────────────────────────────────
DEFAULT_CELL_SIZE_RANGE  = (1.5, 4.0)   # mm
DEFAULT_WALL_RANGE       = (0.15, 0.6)  # mm
DEFAULT_NUM_CELLS        = (3, 3, 3)    # 3×3×3 单元阵列
DEFAULT_RESOLUTION       = 100           # Marching Cubes 网格分辨率
TPMS_TYPES_LIST = list(TPMS_TYPE)


def latin_hypercube_params(n_samples: int,
                           cell_range: tuple,
                           wall_range: tuple,
                           seed: int = 42) -> np.ndarray:
    """
    在参数空间中进行拉丁超立方采样

    参数空间:
      dim 0: cell_size (mm)
      dim 1: wall_thickness (mm)
      dim 2: tpms_type (categorical, 0~4)
    """
    sampler = qmc.LatinHypercube(d=2, seed=seed)
    unit = sampler.random(n=n_samples)  # (n, 2) in [0, 1]

    # 连续参数缩放
    cell_sizes = unit[:, 0] * (cell_range[1] - cell_range[0]) + cell_range[0]
    walls      = unit[:, 1] * (wall_range[1] - wall_range[0]) + wall_range[0]

    # 类型均匀分配
    type_ids = np.linspace(0, len(TPMS_TYPES_LIST) - 1, n_samples).astype(int)

    return cell_sizes, walls, type_ids


def generate_samples(output_dir: str,
                     n_samples: int,
                     cell_range: tuple,
                     wall_range: tuple,
                     num_cells: tuple,
                     resolution: int,
                     seed: int = 42) -> list:
    """
    批量生成 TPMS STL 文件

    Returns:
        manifest: 每个样本的元数据列表
    """
    output_dir = Path(output_dir)
    stl_dir    = output_dir / "stl"
    stl_dir.mkdir(parents=True, exist_ok=True)

    generator = TPMSMeshGenerator(resolution=resolution)

    cell_sizes, walls, type_ids = latin_hypercube_params(
        n_samples, cell_range, wall_range, seed
    )

    manifest = []

    for i in tqdm(range(n_samples), desc="Generating TPMS STL"):
        tpms_type    = TPMS_TYPES_LIST[type_ids[i]]
        cell_size    = round(float(cell_sizes[i]), 3)
        wall         = round(float(walls[i]), 3)
        type_name    = tpms_type.value

        # 跳过壁厚 > 单元尺寸的情况（物理无意义）
        if wall >= cell_size * 0.9:
            wall = cell_size * 0.85

        try:
            vertices, faces = generator.generate(
                tpms_type=tpms_type,
                cell_size=cell_size,
                wall_thickness=wall,
                num_cells=num_cells,
            )
        except Exception as e:
            print(f"  ⚠ Sample {i} failed: {e}")
            continue

        # 保存 STL
        fname = f"tpms_{i:04d}_{type_name}_cs{cell_size}_wt{wall}.stl"
        fpath = stl_dir / fname
        save_stl_numpy(vertices, faces, str(fpath), binary=True)

        # 计算统计
        stats = compute_mesh_stats(vertices, faces)

        # 总体积估算 (单元总体积)
        total_vol = (num_cells[0] * cell_size) * \
                    (num_cells[1] * cell_size) * \
                    (num_cells[2] * cell_size)

        # JSON 不支持 numpy 类型，全部转成 Python 原生类型
        def _npy_to_native(obj):
            if isinstance(obj, np.integer):  return int(obj)
            elif isinstance(obj, np.floating): return float(obj)
            elif isinstance(obj, np.ndarray):  return obj.tolist()
            return obj

        sample_meta = {
            "id": int(i),
            "type": type_name,
            "type_display": TPMS_DISPLAY_NAMES[tpms_type],
            "cell_size_mm": float(cell_size),
            "wall_thickness_mm": float(wall),
            "num_cells": list(num_cells),
            "num_cells_total": int(np.prod(num_cells)),
            "lattice_volume_mm3": float(stats["volume_mm3"]),
            "total_volume_mm3": float(total_vol),
            "volume_fraction": float(stats["volume_mm3"]) / float(total_vol) if total_vol > 0 else 0.0,
            "surface_area_mm2": float(stats["surface_area_mm2"]),
            "num_vertices": int(stats["num_vertices"]),
            "num_faces": int(stats["num_faces"]),
            "bbox_mm": [float(v) for v in stats["bbox_size"]],
            "stl_file": str(fpath),
        }
        sample_meta = _npy_to_native(sample_meta)
        manifest.append(sample_meta)

    return manifest


def main():
    parser = argparse.ArgumentParser(description="批量生成 TPMS 点阵 STL")
    parser.add_argument("--output-dir",  type=str, default="data/raw")
    parser.add_argument("--n-samples",   type=int, default=200)
    parser.add_argument("--cell-range", type=float, nargs=2, default=DEFAULT_CELL_SIZE_RANGE)
    parser.add_argument("--wall-range", type=float, nargs=2, default=DEFAULT_WALL_RANGE)
    parser.add_argument("--num-cells",  type=int, nargs=3, default=DEFAULT_NUM_CELLS)
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--seed",        type=int, default=42)
    parser.add_argument("--config",      type=str, default=None)
    args = parser.parse_args()

    if args.config:
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
            gen_cfg = cfg.get("generation", {})
            args.output_dir  = gen_cfg.get("output_dir", args.output_dir)
            args.n_samples  = gen_cfg.get("n_samples", args.n_samples)
            args.cell_range = tuple(gen_cfg.get("cell_size_range", list(DEFAULT_CELL_SIZE_RANGE)))
            args.wall_range = tuple(gen_cfg.get("wall_range", list(DEFAULT_WALL_RANGE)))
            args.num_cells  = tuple(gen_cfg.get("num_cells", list(DEFAULT_NUM_CELLS)))
            args.resolution = gen_cfg.get("resolution", args.resolution)
            args.seed       = gen_cfg.get("seed", args.seed)

    print("=" * 60)
    print("TPMS 点阵批量生成器")
    print(f"  输出目录: {args.output_dir}")
    print(f"  样本数量: {args.n_samples}")
    print(f"  单元尺寸范围: {args.cell_range} mm")
    print(f"  壁厚范围: {args.wall_range} mm")
    print(f"  阵列: {args.num_cells[0]}×{args.num_cells[1]}×{args.num_cells[2]}")
    print(f"  网格分辨率: {args.resolution}")
    print("=" * 60)

    manifest = generate_samples(
        output_dir  = args.output_dir,
        n_samples   = args.n_samples,
        cell_range  = args.cell_range,
        wall_range  = args.wall_range,
        num_cells   = args.num_cells,
        resolution  = args.resolution,
        seed        = args.seed,
    )

    # 保存 manifest
    manifest_path = Path(args.output_dir) / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 完成！生成了 {len(manifest)} 个样本")
    print(f"   Manifest: {manifest_path}")

    # 打印统计摘要
    vol_fracs = [s["volume_fraction"] for s in manifest]
    print(f"\n📊 体积分数统计:")
    print(f"   均值: {np.mean(vol_fracs):.3f}")
    print(f"   范围: [{np.min(vol_fracs):.3f}, {np.max(vol_fracs):.3f}]")


if __name__ == "__main__":
    main()
