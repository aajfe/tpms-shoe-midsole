"""
TPMS 隐式函数定义 — 五种标准类型

每种 TPMS 由一个隐式方程 G(x,y,z)=0 定义。
通过调节 level 值和系数，可以控制厚度/孔隙率。
"""

import numpy as np
from enum import Enum
from typing import Callable


class TPMS_TYPE(Enum):
    GYROID      = "gyroid"
    SCHWARZ_P   = "schwarz_p"
    SCHWARZ_D   = "schwarz_d"
    DIAMOND     = "diamond"
    PRIMITIVE   = "primitive"


# 每个单元的周期长度
PERIOD = 2 * np.pi


def gyroid(x: np.ndarray, y: np.ndarray, z: np.ndarray,
           level: float = 0.0, a: float = 1.0) -> np.ndarray:
    """
    Gyroid 隐式方程:
        sin(x)cos(y) + sin(y)cos(z) + sin(z)cos(x) = 0

    Args:
        x, y, z: 坐标数组 (同形状)
        level: 隐式方程偏移量，控制厚度
        a: 缩放因子
    Returns:
        G(x,y,z) 数组
    """
    x, y, z = x / a, y / a, z / a
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x) - level


def schwarz_p(x: np.ndarray, y: np.ndarray, z: np.ndarray,
              level: float = 0.0, a: float = 1.0) -> np.ndarray:
    """
    Schwarz-P (Primitive) 隐式方程:
        cos(x) + cos(y) + cos(z) = 0
    """
    x, y, z = x / a, y / a, z / a
    return np.cos(x) + np.cos(y) + np.cos(z) - level


def schwarz_d(x: np.ndarray, y: np.ndarray, z: np.ndarray,
              level: float = 0.0, a: float = 1.0) -> np.ndarray:
    """
    Schwarz-D (Neovius) 隐式方程:
        3*cos(x)cos(y)cos(z) - sin(x)sin(y)sin(z) = 0
    """
    x, y, z = x / a, y / a, z / a
    return (3.0 * np.cos(x) * np.cos(y) * np.cos(z)
            - np.sin(x) * np.sin(y) * np.sin(z) - level)


def diamond(x: np.ndarray, y: np.ndarray, z: np.ndarray,
            level: float = 0.0, a: float = 1.0) -> np.ndarray:
    """
    Diamond 隐式方程:
        cos(x)sin(y) + cos(y)sin(z) + cos(z)sin(x) = 0
    """
    x, y, z = x / a, y / a, z / a
    return (np.cos(x) * np.sin(y)
          + np.cos(y) * np.sin(z)
          + np.cos(z) * np.sin(x) - level)


def primitive(x: np.ndarray, y: np.ndarray, z: np.ndarray,
              level: float = 0.0, a: float = 1.0) -> np.ndarray:
    """
    Primitive TPMS 隐式方程:
        cos(x) + cos(y) + cos(z) + 1 = 0 (等价于 shifted Schwarz-P)
    """
    x, y, z = x / a, y / a, z / a
    return np.cos(x) + np.cos(y) + np.cos(z) + 1.0 - level


TPMS_FUNCTIONS = {
    TPMS_TYPE.GYROID:    gyroid,
    TPMS_TYPE.SCHWARZ_P: schwarz_p,
    TPMS_TYPE.SCHWARZ_D: schwarz_d,
    TPMS_TYPE.DIAMOND:   diamond,
    TPMS_TYPE.PRIMITIVE: primitive,
}

TPMS_DISPLAY_NAMES = {
    TPMS_TYPE.GYROID:    "Gyroid",
    TPMS_TYPE.SCHWARZ_P: "Schwarz-P",
    TPMS_TYPE.SCHWARZ_D: "Schwarz-D (Neovius)",
    TPMS_TYPE.DIAMOND:   "Diamond",
    TPMS_TYPE.PRIMITIVE: "Primitive",
}


def get_implicit_function(tpms_type: TPMS_TYPE) -> Callable:
    """根据类型返回隐式函数"""
    return TPMS_FUNCTIONS[tpms_type]


def get_level_for_volume_fraction(tpms_type: TPMS_TYPE,
                                   volume_fraction: float,
                                   num_samples: int = 50000) -> float:
    """
    二分搜索找到给定体积分数对应的 level 值

    Args:
        tpms_type: TPMS 类型
        volume_fraction: 目标体积分数 (0~1)，即固体体积/总体积
        num_samples: 采样点数量用于估算体积分数
    Returns:
        对应的 level 值
    """
    fn = get_implicit_function(tpms_type)

    # 在单位立方体内采样估算体积分数
    rng = np.random.default_rng(42)
    pts = rng.random((num_samples, 3)) * PERIOD

    lo, hi = -3.0, 3.0
    for _ in range(50):
        mid = (lo + hi) / 2
        # level > 0 时，|G| < level 区域是固体
        vals = fn(pts[:, 0], pts[:, 2], pts[:, 2], level=mid)
        est = np.mean(np.abs(vals) < 0.5)  # 粗略近似
        if est < volume_fraction:
            lo = mid
        else:
            hi = mid
    return mid


def standard_unit_cube_transform(x: np.ndarray, y: np.ndarray, z: np.ndarray,
                                  cell_size: float) -> tuple:
    """
    将 [0, cell_size] 范围内的坐标映射到 [0, 2π]（TPMS 标准周期）
    """
    scale = PERIOD / cell_size
    return x * scale, y * scale, z * scale
