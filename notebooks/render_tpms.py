#!/usr/bin/env python3
"""
TPMS 三维渲染可视化

生成高质量 PNG/PDF 可视图，展示 5 种 TPMS 结构及其网格。

用法:
    python notebooks/render_tpms.py --output-dir figs/
    python notebooks/render_tpms.py --show --type gyroid --cell-size 3.0 --wall 0.25
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tpms.implicit_functions import TPMS_TYPE, TPMS_DISPLAY_NAMES, get_implicit_function, PERIOD
from tpms.mesh.mesh_generator import TPMSMeshGenerator
from tpms.io.stl_io import load_stl_numpy


def render_isosurface_3d(tpms_type: TPMS_TYPE,
                          cell_size: float = 2.5,
                          wall_thickness: float = 0.3,
                          num_cells: tuple = (2, 2, 2),
                          resolution: int = 80,
                          ax=None,
                          color: str = "#2196F3",
                          alpha: float = 0.85,
                          title: str = None):
    """
    渲染 3D 等值面（使用 Marching Cubes 网格）

    Args:
        ax: matplotlib 3D axes
        color: 表面颜色
        alpha: 透明度
    Returns:
        fig, ax
    """
    generator = TPMSMeshGenerator(resolution=resolution)
    vertices, faces = generator.generate(
        tpms_type=tpms_type,
        cell_size=cell_size,
        wall_thickness=wall_thickness,
        num_cells=num_cells,
    )

    if ax is None:
        fig = plt.figure(figsize=(8, 7))
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig = ax.figure

    # 绘制三角形网格
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    triangles = vertices[faces]
    collection = Poly3DCollection(
        triangles, alpha=alpha, facecolor=color,
        edgecolor='none', linewidth=0
    )
    ax.add_collection3d(collection)

    # 设置轴范围
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    ax.set_xlim(bbox_min[0], bbox_max[0])
    ax.set_ylim(bbox_min[1], bbox_max[1])
    ax.set_zlim(bbox_min[2], bbox_max[2])

    # 隐藏坐标轴
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w')
    ax.yaxis.pane.set_edgecolor('w')
    ax.zaxis.pane.set_edgecolor('w')

    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    else:
        ax.set_title(TPMS_DISPLAY_NAMES[tpms_type], fontsize=13, fontweight='bold')

    ax.view_init(elev=25, azim=35)

    return fig, ax


def plot_all_types(cell_size: float = 2.5,
                   wall_thickness: float = 0.3,
                   num_cells: tuple = (2, 2, 2),
                   output_path: str = None):
    """
    一张图展示所有 5 种 TPMS 类型
    """
    colors = ["#1976D2", "#388E3C", "#D32F2F", "#7B1FA2", "#E64A19"]

    fig = plt.figure(figsize=(18, 4))
    fig.suptitle("Five Standard TPMS Lattice Types", fontsize=16, fontweight='bold', y=1.02)

    for i, tpms_type in enumerate(TPMS_TYPE):
        ax = fig.add_subplot(1, 5, i + 1, projection='3d')
        color = colors[i % len(colors)]

        generator = TPMSMeshGenerator(resolution=80)
        try:
            vertices, faces = generator.generate(
                tpms_type=tpms_type,
                cell_size=cell_size,
                wall_thickness=wall_thickness,
                num_cells=num_cells,
            )

            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            triangles = vertices[faces]
            collection = Poly3DCollection(
                triangles, alpha=0.9, facecolor=color, edgecolor='none'
            )
            ax.add_collection3d(collection)

            bbox_min = vertices.min(axis=0)
            bbox_max = vertices.max(axis=0)
            for lims, bmin, bmax in zip(
                [ax.set_xlim, ax.set_ylim, ax.set_zlim],
                bbox_min, bbox_max
            ):
                lims(bmin, bmax)
        except Exception as e:
            ax.text(0.5, 0.5, f"Failed:\n{e}", transform=ax.transAxes,
                    ha='center', va='center', fontsize=8)

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.xaxis.pane.set_edgecolor('w')
        ax.yaxis.pane.set_edgecolor('w')
        ax.zaxis.pane.set_edgecolor('w')
        ax.set_title(TPMS_DISPLAY_NAMES[tpms_type], fontsize=12, fontweight='bold')
        ax.view_init(elev=20, azim=30 + i * 15)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_volume_fraction_sweep(tpms_type: TPMS_TYPE = TPMS_TYPE.GYROID,
                               cell_size: float = 3.0,
                               num_cells: tuple = (2, 2, 2),
                               output_path: str = None):
    """
    展示不同壁厚（体积分数）对结构的影响
    """
    wall_thicknesses = [0.15, 0.25, 0.35, 0.50]

    fig = plt.figure(figsize=(16, 4))
    fig.suptitle(f"{TPMS_DISPLAY_NAMES[tpms_type]} — Volume Fraction Sweep",
                 fontsize=15, fontweight='bold')

    for i, wt in enumerate(wall_thicknesses):
        ax = fig.add_subplot(1, 4, i + 1, projection='3d')

        generator = TPMSMeshGenerator(resolution=80)
        try:
            vertices, faces = generator.generate(
                tpms_type=tpms_type,
                cell_size=cell_size,
                wall_thickness=wt,
                num_cells=num_cells,
            )
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            triangles = vertices[faces]
            collection = Poly3DCollection(
                triangles, alpha=0.9, facecolor="#1976D2", edgecolor='none'
            )
            ax.add_collection3d(collection)

            bbox_min = vertices.min(axis=0)
            bbox_max = vertices.max(axis=0)
            for lims, bmin, bmax in zip(
                [ax.set_xlim, ax.set_ylim, ax.set_zlim],
                bbox_min, bbox_max
            ):
                lims(bmin, bmax)
        except Exception as e:
            pass

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        for spine in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            spine.fill = False
        ax.view_init(elev=20, azim=40)

        # 估算体积分数
        total_vol = cell_size ** 3 * np.prod(num_cells)
        ax.set_title(f"t={wt} mm\n(VF ≈ {wt/cell_size:.2f})",
                     fontsize=11)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=180, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {output_path}")
    else:
        plt.show()

    plt.close()


def plot_cross_section_gyroid(ax=None,
                               cell_size: float = 3.0,
                               wall_thickness: float = 0.3,
                               resolution: int = 200,
                               z_slice: float = None):
    """
    在 2D 平面上绘制 Gyroid 等值线（展示其三维曲面交线）
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(8, 7))

    x = np.linspace(0, cell_size * 2, resolution)
    y = np.linspace(0, cell_size * 2, resolution)
    X, Y = np.meshgrid(x, y)

    if z_slice is None:
        z_slice = cell_size

    Z_val = np.full_like(X, z_slice)

    G = get_implicit_function(TPMS_TYPE.GYROID)
    G_vals = G(X / cell_size * PERIOD,
               Y / cell_size * PERIOD,
               Z_val / cell_size * PERIOD,
               level=0.0)

    # 绘制等值线
    levels = np.linspace(-2, 2, 40)
    cs = ax.contourf(X, Y, G_vals, levels=levels, cmap='RdBu_r', alpha=0.8)
    ax.contour(X, Y, G_vals, levels=[0], colors='black', linewidths=2)
    plt.colorbar(cs, ax=ax, label='G(x,y,z)')
    ax.set_xlabel('x (mm)')
    ax.set_ylabel('y (mm)')
    ax.set_title(f'Gyroid Cross-section at z={z_slice:.2f} mm')
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    return ax


def main():
    parser = argparse.ArgumentParser(description="TPMS 三维渲染工具")
    parser.add_argument("--output-dir", type=str, default="figs/")
    parser.add_argument("--type", type=str, default=None,
                        choices=[t.value for t in TPMS_TYPE])
    parser.add_argument("--cell-size", type=float, default=2.5)
    parser.add_argument("--wall", type=float, default=0.3)
    parser.add_argument("--num-cells", type=int, nargs=3, default=[2, 2, 2])
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--all-types", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--cross-section", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.style.use('default')

    if args.all_types:
        plot_all_types(
            cell_size=args.cell_size,
            wall_thickness=args.wall,
            num_cells=tuple(args.num_cells),
            output_path=str(out_dir / "all_types.png") if not args.show else None
        )

    if args.sweep:
        plot_volume_fraction_sweep(
            tpms_type=TPMS_TYPE(args.type) if args.type else TPMS_TYPE.GYROID,
            cell_size=args.cell_size,
            num_cells=tuple(args.num_cells),
            output_path=str(out_dir / "vf_sweep.png") if not args.show else None
        )

    if args.cross_section:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        z_slices = [0.5, 1.5, 3.0, 4.5]
        for ax, z in zip(axes.flat, z_slices):
            plot_cross_section_gyroid(ax, cell_size=args.cell_size,
                                       wall_thickness=args.wall, z_slice=z)
        plt.tight_layout()
        out_path = str(out_dir / "gyroid_cross_section.png")
        plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {out_path}")
        plt.close()

    if args.type and not args.all_types and not args.sweep and not args.cross_section:
        fig, ax = plt.subplots(1, 1, figsize=(8, 7), subplot_kw={'projection': '3d'})
        plot_isosurface_3d(
            tpms_type=TPMS_TYPE(args.type),
            cell_size=args.cell_size,
            wall_thickness=args.wall,
            num_cells=tuple(args.num_cells),
            ax=ax,
            title=f"{TPMS_DISPLAY_NAMES[TPMS_TYPE(args.type)]} (cs={args.cell_size}, wt={args.wall})"
        )
        out_path = str(out_dir / f"{args.type}_3d.png")
        plt.savefig(out_path, dpi=180, bbox_inches='tight', facecolor='white')
        print(f"✅ Saved: {out_path}")
        plt.close()


if __name__ == "__main__":
    main()
