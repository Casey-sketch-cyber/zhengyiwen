"""T4 整图层视觉拥挤度与视觉复杂度特征提取模块。

本模块实现不依赖元素框的整图层拥挤度与复杂度指标，对应 RESEARCH_PLAN.md 第 6.3 节与
TASKS.md T4：
1. Feature Congestion（Rosenholtz, Li, & Nakano, 2007）：向量化移植自官方 MATLAB
   ``VisualClutterJune07`` / Aalto AIM2 ``visual-clutter`` 实现，并支持返回像素级
   ``fc_map`` 供后续计算元素周边环带拥挤；
2. Subband Entropy（Rosenholtz et al., 2007）：3 尺度 × 4 方向可操控金字塔子带熵；
3. Edge Density（Rosenholtz et al., 2007；Mack & Oliva, 2004）：Canny 边缘像素占比；
4. Bravo & Farid（2008）多尺度分割拥挤：多尺度 Felzenszwalb 分割区域数对数均值；
5. AIM（Oulasvirta et al., 2018）及方案 6.3 节整图复杂度指标：色彩丰富度
   （Hasler & Süsstrunk, 2003）、留白比例、主背景占比、JPEG/PNG 压缩复杂度、
   左右对称性、视觉平衡度、亮度与饱和度统计。

说明：
- 当环境安装了 ``pyrtools``（如 Colab/Linux）时，Gaussian 金字塔、上采样与可操控
  金字塔直接调用 ``pyrtools``，与参考实现保持最高精度一致；
- 当环境未安装 ``pyrtools``（如本地 Windows 单元测试环境）时，自动回退到纯
  NumPy/SciPy 等价实现，确保跨平台可测试与可复现。
"""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage, signal
from skimage import feature, segmentation, transform

try:  # pragma: no cover - 仅在安装 pyrtools 的环境启用精确参考后端
    import pyrtools as pt

    _HAS_PYRTOOLS = True
except ImportError:  # pragma: no cover
    pt = None
    _HAS_PYRTOOLS = False

try:  # pragma: no cover - 可选 OpenCV 加速路径
    import cv2

    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    cv2 = None
    _HAS_CV2 = False


# Rosenholtz (2007) Feature Congestion 固定常数（与官方 MATLAB 实现严格一致）
_FC_COLOR_WEIGHT = 0.2088
_FC_CONTRAST_WEIGHT = 0.0660
_FC_ORIENT_WEIGHT = 0.0269
_FC_DELTA_L2 = 0.0007**2
_FC_DELTA_A2 = 0.1**2
_FC_DELTA_B2 = 0.05**2
_FC_ORIENT_ENERGY_NOISE = 1.0
_FC_ORIENT_COV_NOISE = 0.001
_FC_DEFAULT_5TAP = np.array([0.05, 0.25, 0.4, 0.25, 0.05], dtype=np.float64)
_BINOM5_1D = np.array([0.0625, 0.25, 0.375, 0.25, 0.0625], dtype=np.float64)


def _ensure_rgb_uint8(img_rgb: np.ndarray) -> np.ndarray:
    """将输入图像规范为 H×W×3 uint8 RGB 数组。"""
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    elif arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"输入图像形状应为 (H, W, 3) 或 (H, W)，实际为 {arr.shape}")

    if np.issubdtype(arr.dtype, np.floating):
        max_val = float(np.nanmax(arr)) if arr.size > 0 else 1.0
        if max_val <= 1.0 + 1e-6:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    else:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def resize_max_side(img_rgb: np.ndarray, max_side: int) -> np.ndarray:
    """仅当图像长边超过 max_side 时按比例缩小（LANCZOS 重采样）。"""
    rgb = _ensure_rgb_uint8(img_rgb)
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    pil_img = Image.fromarray(rgb)
    resized = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def resize_to_viewport(
    img_rgb: np.ndarray,
    viewport_w: int = 960,
    viewport_h: int = 600,
) -> np.ndarray:
    """将图像等比缩放到指定呈现视口内（模拟 UEyes 1920×1200 等比呈现视角尺度）。"""
    rgb = _ensure_rgb_uint8(img_rgb)
    h, w = rgb.shape[:2]
    scale = min(viewport_w / float(w), viewport_h / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    if new_w == w and new_h == h:
        return rgb
    resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.BICUBIC
    resized = Image.fromarray(rgb).resize((new_w, new_h), resample)
    return np.asarray(resized, dtype=np.uint8)


def _rgb_to_rosenholtz_lab(img_rgb: np.ndarray) -> np.ndarray:
    """按 Rosenholtz (2007) MATLAB ``RGB2Lab.m`` 口径转换至 CIELAB。

    注意：原 MATLAB 实现将 ``[0, 1]`` 线性 sRGB 转 XYZ 后直接除以
    ``(95.047, 100.000, 108.833)``（未先乘 100），使 L/a/b 处于与其噪声正则项
    ``deltaL2=0.0007^2, deltaa2=0.1^2, deltab2=0.05^2`` 及权重常数匹配的尺度。
    若改用标准 ``skimage.color.rgb2lab`` 会导致数值偏离两个数量级。
    """
    im = _ensure_rgb_uint8(img_rgb).astype(np.float32) / np.float32(255.0)
    mask = im >= np.float32(0.04045)
    lin = np.empty_like(im)
    lin[mask] = ((im[mask] + np.float32(0.055)) / np.float32(1.055)) ** np.float32(2.4)
    lin[~mask] = im[~mask] / np.float32(12.92)

    matrix = np.array(
        [
            [0.412453, 0.357580, 0.180423],
            [0.212671, 0.715160, 0.072169],
            [0.019334, 0.119193, 0.950227],
        ],
        dtype=np.float64,
    )
    c_im = np.tensordot(lin.astype(np.float64), matrix.T, axes=([2], [0]))
    c_im[:, :, 0] /= 95.047
    c_im[:, :, 1] /= 100.000
    c_im[:, :, 2] /= 108.833

    mask_xyz = c_im >= 0.008856
    f_im = np.empty_like(c_im)
    f_im[mask_xyz] = np.cbrt(c_im[mask_xyz])
    f_im[~mask_xyz] = 7.787 * c_im[~mask_xyz] + 16.0 / 116.0

    im_lab = np.empty_like(f_im)
    im_lab[:, :, 0] = 116.0 * f_im[:, :, 1] - 16.0
    im_lab[:, :, 1] = 500.0 * (f_im[:, :, 0] - f_im[:, :, 1])
    im_lab[:, :, 2] = 200.0 * (f_im[:, :, 1] - f_im[:, :, 2])
    return im_lab.astype(np.float32)


@lru_cache(maxsize=32)
def _rr_gauss_filter_1d(halfsupport: int, sigma: float, center: float = 0.0) -> np.ndarray:
    """生成 1D 归一化高斯核（对应 ``RRgaussfilter1D``）。"""
    t = np.arange(-halfsupport, halfsupport + 1, dtype=np.float64)
    kernel = np.exp(-((t - center) ** 2) / (2.0 * sigma**2))
    kernel /= float(np.sum(kernel))
    return kernel


@lru_cache(maxsize=16)
def _dog1_filter_1d(halfsupport: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """生成 DoG1 内外高斯 1D 核（对应 ``DoG1filter``）。"""
    sig_in = 0.71 * sigma
    sig_out = 1.14 * sigma
    t = np.arange(-halfsupport, halfsupport + 1, dtype=np.float64)
    gi = np.exp(-(t**2) / (2.0 * sig_in**2))
    gi /= float(np.sum(gi))
    go = np.exp(-(t**2) / (2.0 * sig_out**2))
    go /= float(np.sum(go))
    return gi, go


def _rr_overlap_conv_1d(arr: np.ndarray, kernel_1d: np.ndarray, axis: int) -> np.ndarray:
    """1D 可分离版 ``RRoverlapconv``，仅对与图像重叠的核权重做归一化。"""
    arr64 = np.asarray(arr, dtype=np.float64)
    k = np.asarray(kernel_1d, dtype=np.float64)
    if _HAS_CV2:  # pragma: no cover
        k_flip = k[::-1]
        k2d = k_flip.reshape(1, -1) if axis == 1 else k_flip.reshape(-1, 1)
        out = cv2.filter2D(
            arr64, cv2.CV_64F, np.ascontiguousarray(k2d), borderType=cv2.BORDER_CONSTANT
        )
    else:
        out = ndimage.convolve1d(arr64, k, axis=axis, mode="constant", cval=0.0)
    length = arr64.shape[axis]
    overlap = ndimage.convolve1d(
        np.ones(length, dtype=np.float64), k, axis=0, mode="constant", cval=0.0
    )
    k_sum = float(np.sum(k))
    scale = np.where(overlap > 0.0, k_sum / overlap, 0.0)
    if axis == 1:
        return out * scale[np.newaxis, :]
    return out * scale[:, np.newaxis]


def _rr_overlap_conv_sep(arr: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    """依次沿水平（axis=1）和垂直（axis=0）执行可分离 ``RRoverlapconv``。"""
    tmp = _rr_overlap_conv_1d(arr, kernel_1d, axis=1)
    return _rr_overlap_conv_1d(tmp, kernel_1d, axis=0)


def _filt2_1d(arr: np.ndarray, kernel_1d: np.ndarray, axis: int) -> np.ndarray:
    """1D 奇反射（``BORDER_REFLECT_101`` / ``mirror``）滤波，对应 ``filt2`` 的 1D 情形。"""
    arr64 = np.asarray(arr, dtype=np.float64)
    k = np.asarray(kernel_1d, dtype=np.float64)
    if arr64.shape[axis] <= len(k):
        pad = len(k)
        pad_width = [(0, 0), (pad, pad)] if axis == 1 else [(pad, pad), (0, 0)]
        padded = np.pad(arr64, pad_width, mode="reflect")
        out = ndimage.convolve1d(padded, k, axis=axis, mode="constant", cval=0.0)
        return out[:, pad : pad + arr64.shape[1]] if axis == 1 else out[pad : pad + arr64.shape[0], :]
    if _HAS_CV2:  # pragma: no cover
        k_flip = k[::-1]
        k2d = k_flip.reshape(1, -1) if axis == 1 else k_flip.reshape(-1, 1)
        return cv2.filter2D(
            arr64, cv2.CV_64F, np.ascontiguousarray(k2d), borderType=cv2.BORDER_REFLECT_101
        )
    return ndimage.convolve1d(arr64, k, axis=axis, mode="mirror")


def _filt2_2d(arr: np.ndarray, kernel_2d: np.ndarray) -> np.ndarray:
    """2D 奇反射卷积，对应 ``filt2(kernel, im, 'odd')``，速度较 ``convolve2d`` 提升数十倍。"""
    arr64 = np.asarray(arr, dtype=np.float64)
    k = np.asarray(kernel_2d, dtype=np.float64)
    ky, kx = k.shape
    iy, ix = arr64.shape
    padded = np.pad(arr64, ((ky, ky), (kx, kx)), mode="reflect")
    if _HAS_CV2:  # pragma: no cover
        # cv2.filter2D 执行相关运算，翻转核 180° 等价于精确 2D 卷积
        k_flip = np.ascontiguousarray(k[::-1, ::-1], dtype=np.float64)
        conv = cv2.filter2D(padded, cv2.CV_64F, k_flip, borderType=cv2.BORDER_CONSTANT)
    else:
        conv = signal.oaconvolve(padded, k, mode="same")
    return conv[ky : ky + iy, kx : kx + ix]


def _reduce_image(image0: np.ndarray, kernel_1d: np.ndarray | None = None) -> np.ndarray:
    """按 Rosenholtz ``reduce`` 对单通道图像做 1D 可分离滤波并隔行隔列下采样。"""
    k = _FC_DEFAULT_5TAP if kernel_1d is None else np.asarray(kernel_1d, dtype=np.float64)
    horiz = _filt2_1d(image0, k, axis=1)
    half_w = horiz[:, ::2]
    vert = _filt2_1d(half_w, k, axis=0)
    return vert[::2, :]


def _rr_overlap_conv_expand(arr: np.ndarray, kernel_1d: np.ndarray | None = None) -> np.ndarray:
    """按 ``RRoverlapconvexpand`` 2 倍零插值并进行重叠归一化平滑。"""
    k = (_FC_DEFAULT_5TAP if kernel_1d is None else np.asarray(kernel_1d, dtype=np.float64)) * 2.0
    ysize, xsize = arr.shape
    tmp = np.zeros((ysize, 2 * xsize), dtype=np.float64)
    tmp[:, ::2] = arr
    tmp = _rr_overlap_conv_1d(tmp, k, axis=1)
    out = np.zeros((2 * ysize, 2 * xsize), dtype=np.float64)
    out[::2, :] = tmp
    out = _rr_overlap_conv_1d(out, k, axis=0)
    return out


def _imrotate_skimage(im: np.ndarray, angle: float) -> np.ndarray:
    """复现 ``visual_clutter.utils.imrotate_skimage``（双三次旋转并保持原值域）。"""
    im_min = float(np.min(im))
    im_range = float(np.max(im)) - im_min
    if im_range <= 0.0:
        return im.copy()
    normed = (im - im_min) / im_range
    rotated = transform.rotate(normed, angle, order=3, resize=False)
    return rotated * im_range + im_min


@lru_cache(maxsize=8)
def _get_orient_kernels(sigma: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """缓存 4 方向二阶导数 DoOG 滤波器 (H, V, L, R)，对应 ``orient_filtnew``。"""
    halfsupport = round(3 * sigma)
    gx = _rr_gauss_filter_1d(halfsupport, sigma)
    gy_a = _rr_gauss_filter_1d(halfsupport, sigma, sigma)
    gy_b = _rr_gauss_filter_1d(halfsupport, sigma, 0.0)
    gy_c = _rr_gauss_filter_1d(halfsupport, sigma, -sigma)

    ga = np.outer(gy_a, gx)
    ga /= float(np.sum(ga))
    gb = np.outer(gy_b, gx)
    gb /= float(np.sum(gb))
    gc = np.outer(gy_c, gx)
    gc /= float(np.sum(gc))

    h_kern = -ga + 2.0 * gb - gc
    v_kern = h_kern.T

    gga_p = _imrotate_skimage(ga, 45.0)
    gga_p /= float(np.sum(gga_p))
    ggb_p = _imrotate_skimage(gb, 45.0)
    ggb_p /= float(np.sum(ggb_p))
    ggc_p = _imrotate_skimage(gc, 45.0)
    ggc_p /= float(np.sum(ggc_p))
    r_kern = -gga_p + 2.0 * ggb_p - ggc_p

    gga_m = _imrotate_skimage(ga, -45.0)
    gga_m /= float(np.sum(gga_m))
    ggb_m = _imrotate_skimage(gb, -45.0)
    ggb_m /= float(np.sum(ggb_m))
    ggc_m = _imrotate_skimage(gc, -45.0)
    ggc_m /= float(np.sum(ggc_m))
    l_kern = -gga_m + 2.0 * ggb_m - ggc_m

    return h_kern, v_kern, l_kern, r_kern


def _build_gaussian_pyramid(
    channel: np.ndarray,
    numlevels: int,
    pyramid_mode: str = "rosenholtz",
) -> list[np.ndarray]:
    """构造单通道高斯金字塔。

    - ``pyramid_mode='rosenholtz'``（默认，T4-r 对齐原版）：严格采用 Rosenholtz (2007)
      原始 MATLAB ``RRgaussianPyramid.m`` / ``reduce.m`` 的 5-tap 核
      ``[0.05, 0.25, 0.4, 0.25, 0.05]`` 与奇反射下采样，与原始 MATLAB 实现一致；
    - ``pyramid_mode='pyrtools_binom5'``：沿用第三方 ``visual-clutter`` 的 ``binom5`` 核，
      仅作向后对照保留。
    """
    if pyramid_mode == "rosenholtz":
        levels: list[np.ndarray] = [channel.astype(np.float64)]
        cur = levels[0]
        for _ in range(1, numlevels):
            cur = _reduce_image(cur, _FC_DEFAULT_5TAP)
            levels.append(cur)
        return levels

    if pyramid_mode == "pyrtools_binom5":
        if _HAS_PYRTOOLS:  # pragma: no cover
            pyr = pt.pyramids.GaussianPyramid(channel.astype(np.float32), height=numlevels)
            return [np.asarray(pyr.pyr_coeffs[(i, 0)], dtype=np.float64) for i in range(numlevels)]
        levels = [channel.astype(np.float64)]
        cur = levels[0]
        for _ in range(1, numlevels):
            horiz = _filt2_1d(cur, _BINOM5_1D, axis=1)
            vert = _filt2_1d(horiz, _BINOM5_1D, axis=0)
            cur = vert[::2, ::2]
            levels.append(cur)
        return levels

    raise ValueError(f"未知 pyramid_mode: {pyramid_mode}")


def _upconv_step2(arr: np.ndarray) -> np.ndarray:
    """将粗尺度拥挤图按 5-tap 核上采样 2 倍，与 ``pt.upConv(..., step=[2,2])`` 对齐。"""
    if _HAS_PYRTOOLS:  # pragma: no cover
        kernel_2d = np.outer(_FC_DEFAULT_5TAP, _FC_DEFAULT_5TAP)
        return np.asarray(
            pt.upConv(
                image=arr,
                filt=kernel_2d,
                edge_type="reflect1",
                step=[2, 2],
                start=[0, 0],
            ),
            dtype=np.float64,
        )

    h, w = arr.shape
    up = np.zeros((2 * h, 2 * w), dtype=np.float64)
    up[::2, ::2] = arr
    horiz = _filt2_1d(up, _FC_DEFAULT_5TAP, axis=1)
    return _filt2_1d(horiz, _FC_DEFAULT_5TAP, axis=0)


def _collapse_clutter_levels(clutter_levels: list[np.ndarray]) -> np.ndarray:
    """跨尺度上采样后逐像素取最大值（向量化替代嵌套 Python 循环）。"""
    clutter_map = clutter_levels[0].copy()
    for scale in range(1, len(clutter_levels)):
        cur = clutter_levels[scale]
        for _ in range(scale):
            cur = _upconv_step2(cur)
        ch = min(clutter_map.shape[0], cur.shape[0])
        cw = min(clutter_map.shape[1], cur.shape[1])
        clutter_map[:ch, :cw] = np.maximum(clutter_map[:ch, :cw], cur[:ch, :cw])
    return clutter_map


def compute_feature_congestion(
    img_rgb: np.ndarray,
    numlevels: int = 3,
    contrast_filt_sigma: float = 1.0,
    contrast_pool_sigma: float | None = None,
    color_pool_sigma: float = 3.0,
    return_maps: bool = False,
    pyramid_mode: str = "rosenholtz",
) -> dict[str, Any]:
    """计算 Rosenholtz (2007) Feature Congestion 拥挤度及三通道分量。

    Parameters
    ----------
    img_rgb:
        RGB 图像数组 ``(H, W, 3)``。
    numlevels:
        高斯金字塔层数，默认 3（Rosenholtz 2007 标准设定）。
    contrast_filt_sigma:
        局部亮度对比 DoG1 滤波器尺度，默认 1.0。
    contrast_pool_sigma:
        对比度方差池化高斯核尺度，默认 ``3 * contrast_filt_sigma``。
    color_pool_sigma:
        CIELAB 色彩协方差池化高斯核尺度，默认 3.0。
    return_maps:
        是否返回像素级拥挤图 ``fc_map`` 及三通道分图（供元素环带拥挤聚合使用）。
    pyramid_mode:
        高斯金字塔核模式，默认 ``'rosenholtz'``（原版 ``[0.05, 0.25, 0.4, 0.25, 0.05]``）。
    """
    if contrast_pool_sigma is None:
        contrast_pool_sigma = 3.0 * contrast_filt_sigma

    lab = _rgb_to_rosenholtz_lab(img_rgb)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    # 对极小图动态限制金字塔层数，避免下采样至 1 像素以下
    min_dim = min(l_ch.shape)
    eff_levels = max(1, min(numlevels, int(np.floor(np.log2(max(min_dim, 2)))) - 1))

    l_pyr = _build_gaussian_pyramid(l_ch, eff_levels, pyramid_mode=pyramid_mode)
    a_pyr = _build_gaussian_pyramid(a_ch, eff_levels, pyramid_mode=pyramid_mode)
    b_pyr = _build_gaussian_pyramid(b_ch, eff_levels, pyramid_mode=pyramid_mode)

    # 1. 色彩拥挤（Color Clutter）：局部 CIELAB 3×3 协方差椭球体积
    color_g = _rr_gauss_filter_1d(round(2 * color_pool_sigma), color_pool_sigma)
    color_levels: list[np.ndarray] = []
    for i in range(eff_levels):
        li, ai, bi = l_pyr[i], a_pyr[i], b_pyr[i]
        dl = _rr_overlap_conv_sep(li, color_g)
        da = _rr_overlap_conv_sep(ai, color_g)
        db = _rr_overlap_conv_sep(bi, color_g)

        c00 = _rr_overlap_conv_sep(li * li, color_g) - dl * dl + _FC_DELTA_L2
        c01 = _rr_overlap_conv_sep(li * ai, color_g) - dl * da
        c02 = _rr_overlap_conv_sep(li * bi, color_g) - dl * db
        c11 = _rr_overlap_conv_sep(ai * ai, color_g) - da * da + _FC_DELTA_A2
        c12 = _rr_overlap_conv_sep(ai * bi, color_g) - da * db
        c22 = _rr_overlap_conv_sep(bi * bi, color_g) - db * db + _FC_DELTA_B2

        det_im = (
            c00 * (c11 * c22 - c12 * c12)
            - c01 * (c01 * c22 - c12 * c02)
            + c02 * (c01 * c12 - c11 * c02)
        )
        color_levels.append(np.sqrt(np.maximum(det_im, 0.0)) ** (1.0 / 3.0))
    color_map = _collapse_clutter_levels(color_levels)

    # 2. 对比度拥挤（Contrast Clutter）：DoG1 响应的局部标准差
    inner_g1, outer_g1 = _dog1_filter_1d(round(contrast_filt_sigma * 3), contrast_filt_sigma)
    contrast_g = _rr_gauss_filter_1d(round(contrast_pool_sigma * 2), contrast_pool_sigma)
    contrast_levels: list[np.ndarray] = []
    for i in range(eff_levels):
        li = l_pyr[i]
        inner = _filt2_1d(_filt2_1d(li, inner_g1, axis=1), inner_g1, axis=0)
        outer = _filt2_1d(_filt2_1d(li, outer_g1, axis=1), outer_g1, axis=0)
        c_energy = np.abs(inner - outer)
        mean_d = _rr_overlap_conv_sep(c_energy, contrast_g)
        mean_d2 = _rr_overlap_conv_sep(c_energy * c_energy, contrast_g)
        contrast_levels.append(np.sqrt(np.abs(mean_d2 - mean_d * mean_d)))
    contrast_map = _collapse_clutter_levels(contrast_levels)

    # 3. 方向拥挤（Orientation Clutter）：4 方向对抗能量 2×2 协方差面积
    filter_scale = (16.0 / 14.0) * 1.75
    opp_pool_scale = 1.75
    orient_pool_scale = 7.0 / 2.0
    h_kern, v_kern, l_kern, r_kern = _get_orient_kernels(filter_scale)
    opp_kernel = _rr_gauss_filter_1d(round(2 * opp_pool_scale), opp_pool_scale)
    orient_big_g = _rr_gauss_filter_1d(round(8 * orient_pool_scale), 4 * orient_pool_scale)

    orient_levels: list[np.ndarray] = []
    for i in range(eff_levels):
        li = l_pyr[i]
        e_h = _filt2_2d(li, h_kern) ** 2
        e_v = _filt2_2d(li, v_kern) ** 2
        e_l = _filt2_2d(li, l_kern) ** 2
        e_r = _filt2_2d(li, r_kern) ** 2

        p_h = _reduce_image(_rr_overlap_conv_expand(e_h, opp_kernel), opp_kernel)
        p_v = _reduce_image(_rr_overlap_conv_expand(e_v, opp_kernel), opp_kernel)
        p_l = _reduce_image(_rr_overlap_conv_expand(e_l, opp_kernel), opp_kernel)
        p_r = _reduce_image(_rr_overlap_conv_expand(e_r, opp_kernel), opp_kernel)

        total = p_h + p_v + p_l + p_r + _FC_ORIENT_ENERGY_NOISE
        cmx = (p_h - p_v) / total
        smx = (p_r - p_l) / total

        dc = _rr_overlap_conv_sep(cmx, orient_big_g)
        ds = _rr_overlap_conv_sep(smx, orient_big_g)

        o00 = _rr_overlap_conv_sep(cmx * cmx, orient_big_g) - dc * dc + _FC_ORIENT_COV_NOISE
        o01 = _rr_overlap_conv_sep(cmx * smx, orient_big_g) - dc * ds
        o11 = _rr_overlap_conv_sep(smx * smx, orient_big_g) - ds * ds + _FC_ORIENT_COV_NOISE

        det_o = np.maximum(o00 * o11 - o01 * o01, 0.0)
        orient_levels.append(det_o**0.25)
    orient_map = _collapse_clutter_levels(orient_levels)

    fc_map = (
        color_map / _FC_COLOR_WEIGHT
        + contrast_map / _FC_CONTRAST_WEIGHT
        + orient_map / _FC_ORIENT_WEIGHT
    )

    result: dict[str, Any] = {
        "feature_congestion": float(np.mean(fc_map)),
        "fc_color": float(np.mean(color_map)),
        "fc_contrast": float(np.mean(contrast_map)),
        "fc_orientation": float(np.mean(orient_map)),
    }
    if return_maps:
        result["fc_map"] = fc_map.astype(np.float32)
        result["fc_color_map"] = color_map.astype(np.float32)
        result["fc_contrast_map"] = contrast_map.astype(np.float32)
        result["fc_orientation_map"] = orient_map.astype(np.float32)
    return result


def _matlab_histc_entropy(vec: np.ndarray) -> float:
    """向量化复现 Rosenholtz (2007) ``entropy``（自然对数 Shannon 熵，单位 nats）。"""
    x = np.asarray(vec, dtype=np.float64).ravel()
    n = x.size
    if n <= 1:
        return 0.0
    vmin = float(np.min(x))
    vmax = float(np.max(x))
    if vmax - vmin <= 1e-12 * max(1.0, abs(vmin), abs(vmax)):
        return 0.0
    nbins = int(np.ceil(np.sqrt(n)))
    if nbins <= 1:
        return 0.0
    edges = np.linspace(vmin, vmax, nbins, endpoint=True, dtype=np.float64)
    idx = np.digitize(x, edges) - 1
    idx = np.clip(idx, 0, len(edges) - 1)
    counts = np.bincount(idx, minlength=len(edges))
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-np.sum(probs * np.log(probs)))


def _fft_steerable_subbands(channel: np.ndarray, wlevels: int = 3, wor: int = 4) -> list[np.ndarray]:
    """纯 NumPy 频域可操控金字塔回退实现（仅在无 ``pyrtools`` 环境使用）。"""
    img = np.asarray(channel, dtype=np.float64)
    h, w = img.shape
    fy = np.fft.fftshift(np.fft.fftfreq(h)) * 2.0 * np.pi
    fx = np.fft.fftshift(np.fft.fftfreq(w)) * 2.0 * np.pi
    gx, gy = np.meshgrid(fx, fy)
    rad = np.sqrt(gx**2 + gy**2)
    rad = np.maximum(rad, 1e-12)
    theta = np.arctan2(gy, gx)

    # Simoncelli 频域径向高通/低通窗
    log_rad = np.log2(rad / np.pi)

    def _high_mask(lr: np.ndarray) -> np.ndarray:
        clipped = np.clip(lr, -1.0, 0.0)
        return np.cos(0.5 * np.pi * clipped)

    def _low_mask(lr: np.ndarray) -> np.ndarray:
        clipped = np.clip(lr, -1.0, 0.0)
        return np.cos(0.5 * np.pi * (clipped + 1.0))

    dft = np.fft.fftshift(np.fft.fft2(img))
    hi0 = _high_mask(log_rad)
    lo0 = _low_mask(log_rad)

    subbands: list[np.ndarray] = []
    # 残差高频带
    subbands.append(np.real(np.fft.ifft2(np.fft.ifftshift(dft * hi0))))

    order = wor - 1
    # 归一化角度增益常数
    from math import factorial

    ang_const = (2.0**order) * factorial(order) / np.sqrt(wor * factorial(2 * order))
    cur_dft = dft * lo0

    for scale in range(wlevels):
        lr_s = log_rad + scale + 1.0
        hi_s = _high_mask(lr_s)
        lo_s = _low_mask(lr_s)
        band_dft = cur_dft * hi_s
        for k in range(wor):
            ang = theta - k * np.pi / wor
            # 折返到 [-pi, pi]
            ang = np.arctan2(np.sin(ang), np.cos(ang))
            ang_mask = np.where(
                np.abs(ang) < 0.5 * np.pi,
                ang_const * (np.cos(ang) ** order),
                0.0,
            )
            # 实部子带（与对称共轭组合等价）
            sb = np.real(np.fft.ifft2(np.fft.ifftshift(band_dft * (ang_mask + ang_mask[::-1, ::-1]))))
            subbands.append(sb)
        cur_dft = cur_dft * lo_s

    # 残差低频带
    subbands.append(np.real(np.fft.ifft2(np.fft.ifftshift(cur_dft))))
    return subbands


def _band_entropies(channel: np.ndarray, wlevels: int = 3, wor: int = 4) -> list[float]:
    """对单通道做可操控金字塔分解并计算所有子带的 Shannon 熵。"""
    if _HAS_PYRTOOLS:  # pragma: no cover
        sf_pyr = pt.pyramids.SteerablePyramidFreq(
            channel.astype(np.float32), height=wlevels, order=wor - 1
        )
        return [_matlab_histc_entropy(sf_pyr.pyr_coeffs[k]) for k in sf_pyr.pyr_coeffs]
    subbands = _fft_steerable_subbands(channel, wlevels=wlevels, wor=wor)
    return [_matlab_histc_entropy(sb) for sb in subbands]


def compute_subband_entropy(
    img_rgb: np.ndarray,
    wlevels: int = 3,
    wght_chrom: float = 0.0625,
) -> float:
    """计算 Rosenholtz (2007) Subband Entropy（子带熵，单位 nats）。"""
    lab = _rgb_to_rosenholtz_lab(img_rgb)
    l_ch = lab[:, :, 0]
    a_ch = lab[:, :, 1]
    b_ch = lab[:, :, 2]

    min_dim = min(l_ch.shape)
    eff_levels = max(1, min(wlevels, int(np.floor(np.log2(max(min_dim, 4)))) - 2))

    en_l = float(np.mean(_band_entropies(l_ch, wlevels=eff_levels, wor=4)))
    total = en_l
    for ch in (a_ch, b_ch):
        if float(np.max(ch) - np.min(ch)) < 0.008:
            ch_in = np.zeros_like(ch)
        else:
            ch_in = ch
        total += wght_chrom * float(np.mean(_band_entropies(ch_in, wlevels=eff_levels, wor=4)))

    return float(total / (1.0 + 2.0 * wght_chrom))


def compute_edge_density(
    img_rgb: np.ndarray,
    sigma: float = 1.0,
    low_threshold: float = 0.1,
    high_threshold: float = 0.2,
) -> float:
    """计算 Canny 边缘像素占比（Edge Density）。"""
    rgb = _ensure_rgb_uint8(img_rgb).astype(np.float64) / 255.0
    gray = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    edges = feature.canny(
        gray,
        sigma=sigma,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )
    return float(np.mean(edges))


def compute_bravo_farid_clutter(
    img_rgb: np.ndarray,
    scales: tuple[int, ...] = (50, 100, 200, 400, 800),
    sigma: float = 0.8,
    min_area_frac: float = 0.001,
    max_side: int = 512,
) -> dict[str, float]:
    """计算 Bravo & Farid (2008) 多尺度图分割拥挤度。

    将图像等比缩放到 ``max_side`` 以保证尺度不变性，在多个 Felzenszwalb 尺度参数
    ``k`` 下统计面积 >= ``min_area_frac`` 的分割区域数 ``N(k)``，返回对数区域数均值
    ``bravo_farid_clutter``、区域数均值 ``bf_regions_mean``、``k=200`` 区域数及对数-对数
    衰减斜率 ``bf_scale_slope``。
    """
    small = resize_max_side(img_rgb, max_side=max_side)
    h, w = small.shape[:2]
    total_px = float(h * w)
    min_size = max(10, int(round(0.0005 * total_px)))
    min_area_px = max(1, int(round(min_area_frac * total_px)))
    img_float = small.astype(np.float64) / 255.0

    counts: list[int] = []
    for k in scales:
        labels = segmentation.felzenszwalb(
            img_float,
            scale=float(k),
            sigma=sigma,
            min_size=min_size,
        )
        _, area_counts = np.unique(labels, return_counts=True)
        valid_n = int(np.sum(area_counts >= min_area_px))
        counts.append(max(valid_n, 1))

    log_counts = np.log1p(np.asarray(counts, dtype=np.float64))
    log_scales = np.log(np.asarray(scales, dtype=np.float64))
    if len(scales) >= 2:
        slope = float(np.polyfit(log_scales, np.log(np.asarray(counts, dtype=np.float64)), 1)[0])
    else:
        slope = 0.0

    k200_idx = scales.index(200) if 200 in scales else len(scales) // 2
    return {
        "bravo_farid_clutter": float(np.mean(log_counts)),
        "bf_regions_mean": float(np.mean(counts)),
        "bf_regions_k200": float(counts[k200_idx]),
        "bf_scale_slope": slope,
    }


def compute_aim_complexity_metrics(img_rgb: np.ndarray) -> dict[str, float]:
    """计算 Aalto Interface Metrics (AIM) 与方案 6.3 节相关的整图复杂度指标。"""
    rgb_u8 = _ensure_rgb_uint8(img_rgb)
    h, w = rgb_u8.shape[:2]
    rgb_f = rgb_u8.astype(np.float64)
    r_ch, g_ch, b_ch = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]

    # 1. Hasler & Süsstrunk (2003) 色彩丰富度（AIM Colorfulness）
    rg = r_ch - g_ch
    yb = 0.5 * (r_ch + g_ch) - b_ch
    std_root = float(np.sqrt(np.std(rg) ** 2 + np.std(yb) ** 2))
    mean_root = float(np.sqrt(np.mean(rg) ** 2 + np.mean(yb) ** 2))
    colorfulness = std_root + 0.3 * mean_root

    # 2. 归一化灰度亮度与留白（平滑低梯度像素占比）
    gray = (0.2126 * r_ch + 0.7152 * g_ch + 0.0722 * b_ch) / 255.0
    smooth = ndimage.gaussian_filter(gray, sigma=0.8)
    gx = ndimage.sobel(smooth, axis=1) / 4.0
    gy = ndimage.sobel(smooth, axis=0) / 4.0
    grad_mag = np.hypot(gx, gy)
    whitespace_ratio = float(np.mean(grad_mag < 0.02))

    # 3. 5-bit 量化主背景色占比与调色板复杂度（Unique Color Clusters）
    q = (rgb_u8 >> 3).astype(np.int32)
    codes = (q[:, :, 0] << 10) | (q[:, :, 1] << 5) | q[:, :, 2]
    uniq_codes, code_counts = np.unique(codes, return_counts=True)
    unique_color_clusters = int(uniq_codes.size)
    dom_code = int(uniq_codes[int(np.argmax(code_counts))])
    dom_r = ((dom_code >> 10) & 31) * 8 + 4
    dom_g = ((dom_code >> 5) & 31) * 8 + 4
    dom_b = (dom_code & 31) * 8 + 4
    l1_bg = np.abs(r_ch - dom_r) + np.abs(g_ch - dom_g) + np.abs(b_ch - dom_b)
    bg_dominant_ratio = float(np.mean(l1_bg <= 24.0))

    # 4. JPEG / PNG 压缩率复杂度（AIM File Size Compression Complexity）
    raw_bytes = float(h * w * 3)
    pil_img = Image.fromarray(rgb_u8)
    jpeg_buf = io.BytesIO()
    pil_img.save(jpeg_buf, format="JPEG", quality=85)
    jpeg_complexity_ratio = float(jpeg_buf.tell() / raw_bytes)

    png_buf = io.BytesIO()
    pil_img.save(png_buf, format="PNG", compress_level=6)
    png_complexity_ratio = float(png_buf.tell() / raw_bytes)

    # 5. 左右对称性（Horizontal Mirror Symmetry）
    half_w = w // 2
    if half_w >= 1:
        left_half = gray[:, :half_w]
        right_half = gray[:, w - half_w :][:, ::-1]
        symmetry_lr = float(np.clip(1.0 - np.mean(np.abs(left_half - right_half)), 0.0, 1.0))
    else:
        symmetry_lr = 1.0

    # 6. 视觉平衡度（Ngo et al. 2003 / AIM Visual Balance）
    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_lum = float(np.median(border_vals))
    weight = np.abs(gray - bg_lum)
    total_w = float(np.sum(weight))
    if total_w <= 1e-9:
        visual_balance = 1.0
    else:
        mid_x = w // 2
        mid_y = h // 2
        w_left = float(np.sum(weight[:, :mid_x]))
        w_right = float(np.sum(weight[:, w - mid_x :]))
        w_top = float(np.sum(weight[:mid_y, :]))
        w_bot = float(np.sum(weight[h - mid_y :, :]))
        bal_lr = abs(w_left - w_right) / max(w_left + w_right, 1e-9)
        bal_tb = abs(w_top - w_bot) / max(w_top + w_bot, 1e-9)
        visual_balance = float(np.clip(1.0 - 0.5 * (bal_lr + bal_tb), 0.0, 1.0))

    # 7. 亮度与 HSV 饱和度统计
    cmax = np.max(rgb_f, axis=2) / 255.0
    cmin = np.min(rgb_f, axis=2) / 255.0
    sat = np.where(cmax > 1e-9, (cmax - cmin) / np.maximum(cmax, 1e-9), 0.0)

    return {
        "colorfulness": float(colorfulness),
        "whitespace_ratio": whitespace_ratio,
        "bg_dominant_ratio": bg_dominant_ratio,
        "jpeg_complexity_ratio": jpeg_complexity_ratio,
        "png_complexity_ratio": png_complexity_ratio,
        "symmetry_lr": symmetry_lr,
        "visual_balance": visual_balance,
        "luminance_mean": float(np.mean(gray)),
        "luminance_std": float(np.std(gray)),
        "hsv_saturation_mean": float(np.mean(sat)),
        "unique_color_clusters": float(unique_color_clusters),
        "color_palette_log": float(np.log1p(unique_color_clusters)),
    }


def compute_all_image_clutter_metrics(
    img_rgb: np.ndarray,
    max_side: int | None = None,
    viewport: tuple[int, int] | None = None,
    return_fc_map: bool = False,
) -> dict[str, Any]:
    """一站式计算单张图像的全部 T4 整图层拥挤度与复杂度指标。

    Parameters
    ----------
    img_rgb:
        原始 RGB 图像数组。
    max_side:
        若指定，仅当长边大于该值时等比缩小（不放大），与 ``viewport`` 互斥。
    viewport:
        若指定 ``(viewport_w, viewport_h)``，按呈现视口等比缩放至统一视角尺度。
    return_fc_map:
        是否同时返回像素级 ``fc_map``（浮点二维数组）。
    """
    if max_side is not None and viewport is not None:
        raise ValueError("max_side 与 viewport 不能同时指定")

    rgb = _ensure_rgb_uint8(img_rgb)
    orig_h, orig_w = rgb.shape[:2]
    if viewport is not None:
        work_img = resize_to_viewport(rgb, viewport_w=viewport[0], viewport_h=viewport[1])
    elif max_side is not None:
        work_img = resize_max_side(rgb, max_side=max_side)
    else:
        work_img = rgb

    fc_res = compute_feature_congestion(work_img, return_maps=return_fc_map)
    se_val = compute_subband_entropy(work_img)
    ed_val = compute_edge_density(work_img)
    bf_res = compute_bravo_farid_clutter(work_img)
    aim_res = compute_aim_complexity_metrics(work_img)

    out: dict[str, Any] = {
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "eval_width": int(work_img.shape[1]),
        "eval_height": int(work_img.shape[0]),
        "pyrtools_backend": bool(_HAS_PYRTOOLS),
        "feature_congestion": fc_res["feature_congestion"],
        "fc_color": fc_res["fc_color"],
        "fc_contrast": fc_res["fc_contrast"],
        "fc_orientation": fc_res["fc_orientation"],
        "subband_entropy": se_val,
        "edge_density": ed_val,
    }
    out.update(bf_res)
    out.update(aim_res)
    if return_fc_map:
        out["fc_map"] = fc_res["fc_map"]
    return out
