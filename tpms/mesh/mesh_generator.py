"""
TPMS 三维网格生成器

使用 Marching Cubes 算法从隐式函数提取等值面。
依赖: numpy, scikit-image (mcubes)

用法:
    generator = TPMSMeshGenerator(resolution=128)
    vertices, faces = generator.generate(
        tpms_type=TPMS_TYPE.GYROID,
        cell_size=2.0,      # mm
        thickness=0.3,       # mm (壁厚)
        num_cells=(2, 2, 2)  # 单元阵列
    )
"""

import numpy as np
from skimage import measure
from pathlib import Path
from typing import Optional, Tuple
from enum import Enum

from tpms.implicit_functions import (
    TPMS_TYPE, get_implicit_function,
    PERIOD, standard_unit_cube_transform
)


class TPMSMeshGenerator:
    """
    TPMS 网格生成器

    通过在规则网格上计算隐式函数值，
    再用 Marching Cubes 提取等值面。
    """

    def __init__(self, resolution: int = 128):
        """
        Args:
            resolution: 每个单元的网格分辨率。
                      越高精度越好，但内存和计算量也越大。
        """
        self.resolution = resolution

    def generate(self,
                 tpms_type: TPMS_TYPE,
                 cell_size: float,
                 wall_thickness: float = 0.3,
                 num_cells: Tuple[int, int, int] = (1, 1, 1),
                 padding: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成 TPMS 网格

        策略：直接提取 G(x,y,z)=0 的等值面（TPMS 表面）。
        wall_thickness 作为元数据记录，不影响几何形状。
        （真实的壁厚通过调节隐式函数 level 标定。）

        Args:
            tpms_type: TPMS 类型
            cell_size: 单元尺寸 (mm)
            wall_thickness: 壁厚 (mm) — 记录用，不改变几何
            num_cells: 单元阵列 (nx, ny, nz)
            padding: 单元之间的间隙 (mm)
        Returns:
            vertices: (N, 3) 顶点坐标 (mm)
            faces: (M, 3) 面片顶点索引
        """
        fn = get_implicit_function(tpms_type)

        # 整体尺寸
        Lx = num_cells[0] * cell_size - padding * (num_cells[0] - 1)
        Ly = num_cells[1] * cell_size - padding * (num_cells[1] - 1)
        Lz = num_cells[2] * cell_size - padding * (num_cells[2] - 1)

        # 网格采样
        nx = max(32, int(self.resolution * num_cells[0]))
        ny = max(32, int(self.resolution * num_cells[1]))
        nz = max(32, int(self.resolution * num_cells[2]))

        x = np.linspace(0, Lx, nx)
        y = np.linspace(0, Ly, ny)
        z = np.linspace(0, Lz, nz)
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

        # 映射到 TPMS 标准周期空间 [0, 2π]
        X_s = X / cell_size * PERIOD
        Y_s = Y / cell_size * PERIOD
        Z_s = Z / cell_size * PERIOD

        # 计算隐式函数值 G(x,y,z) ∈ [-3, 3] 近似
        G = fn(X_s, Y_s, Z_s, level=0.0)

        # 直接提取 G=0 等值面（标准 TPMS 表面）
        level = 0.0

        spacing = (x[1] - x[0], y[1] - y[0], z[1] - z[0])

        verts, faces, normals, values = measure.marching_cubes(
            G, level=level, spacing=spacing
        )

        return verts, faces

    def _thickness_to_level(self, tpms_type: TPMS_TYPE,
                            wall_thickness: float,
                            cell_size: float) -> float:
        """
        将壁厚映射到 level 参数

        Gyroid: level ↑ → 壁厚 ↓ (表面变薄)
        Schwarz: level ↑ → 壁厚 ↑ (表面变厚)

        经验公式，来自文献标定:
        """
        ratio = wall_thickness / cell_size

        if tpms_type == TPMS_TYPE.GYROID:
            # Gyroid: 壁厚与 level 近似线性关系
            # ratio=0.1 → level≈1.5; ratio=0.5 → level≈0.5
            level = 2.5 - 4.0 * ratio
        elif tpms_type in (TPMS_TYPE.SCHWARZ_P, TPMS_TYPE.PRIMITIVE):
            # Schwarz-P: 需要更大的 level 范围
            level = 3.0 - 5.0 * ratio
        elif tpms_type == TPMS_TYPE.SCHWARZ_D:
            level = 2.0 - 3.5 * ratio
        elif tpms_type == TPMS_TYPE.DIAMOND:
            level = 1.8 - 3.0 * ratio
        else:
            level = 1.5 - 2.5 * ratio

        # 限制范围
        return np.clip(level, 0.1, 2.5)

    def generate_with_boundary_box(self,
                                   tpms_type: TPMS_TYPE,
                                   cell_size: float,
                                   wall_thickness: float,
                                   num_cells: Tuple[int, int, int] = (1, 1, 1),
                                   box_thickness: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
        """
        生成 TPMS 网格，并在外层包裹一个实体边界盒（用于 FEM 仿真夹持）

        Args:
            box_thickness: 边界盒壁厚 (mm)
        Returns:
            vertices, faces
        """
        verts_tpms, faces_tpms = self.generate(
            tpms_type, cell_size, wall_thickness, num_cells
        )

        Lx = num_cells[0] * cell_size
        Ly = num_cells[1] * cell_size
        Lz = num_cells[2] * cell_size
        t = box_thickness

        # 边界盒顶点 (实心长方体壳)
        bx0, bx1 = -t, Lx + t
        by0, by1 = -t, Ly + t
        bz0, bz1 = -t, Lz + t

        box_verts = np.array([
            [bx0, by0, bz0], [bx1, by0, bz0], [bx1, by1, bz0], [bx0, by1, bz0],
            [bx0, by0, bz1], [bx1, by0, bz1], [bx1, by1, bz1], [bx0, by1, bz1],
        ], dtype=np.float64)

        # 6 个面（朝外），每个面 2 个三角形
        box_faces = np.array([
            [0, 2, 1], [0, 3, 2],  # z=0
            [4, 5, 6], [4, 6, 7],  # z=1
            [0, 1, 5], [0, 5, 4],  # y=0
            [2, 6, 7], [2, 7, 3],  # y=1
            [0, 4, 7], [0, 7, 3],  # x=0
            [1, 2, 6], [1, 6, 5],  # x=1
        ], dtype=np.int64)

        # 合并
        vertices = np.vstack([verts_tpms, box_verts])
        offset = len(verts_tpms)
        faces = np.vstack([faces_tpms, box_faces + offset])

        return vertices, faces
