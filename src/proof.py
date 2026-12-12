"""Physical verification figure + numbers.
usage: proof.py HOLO.npz FRAME OUT.jpg OUT.txt
"""
import os, sys, json
import numpy as np
import scipy.fft as sf
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from holo import *

FONT = os.environ.get('HOLO_FONT_FILE', 'PingFang.ttc')
font_manager.fontManager.addfont(FONT)
plt.rcParams['font.family'] = [font_manager.FontProperties(fname=FONT).get_name()]
plt.rcParams['axes.unicode_minus'] = False

npz, fi, out_jpg, out_txt = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
qs = np.load(npz)['q']
K = len(qs)
T2 = load_target(fi, 2 * H, 2 * W)
res = {}

# 1. amplitude: the SLM field is A*exp(i*phi) with A an array of exact ones
phi = qs[0].astype(np.float64) * (2 * np.pi / 256)
A = np.ones((N, N))
u0 = A * np.exp(1j * phi)
res['amp_std_exact'] = float(A.std())
res['amp_dev_float64_max'] = float(np.abs(np.abs(u0) - 1).max())
res['phase_levels_used'] = int(len(np.unique(qs[0])))

# 2. Parseval (float64, unitary DFT)
E = sf.fft2(u0, norm='ortho')
res['parseval_rel_err'] = float(abs((np.abs(E) ** 2).sum() - (np.abs(u0) ** 2).sum()) / (np.abs(u0) ** 2).sum())

# 3. reconstructions full / 30 %
mask = np.ones((N, N), np.float32); mask[:, :int(round(0.7 * N))] = 0
I1 = recon(qs[0], pad=2)
If = sum(recon(q, pad=2) for q in qs) / K
Im = sum(recon(q, mask, pad=2) for q in qs) / K
Em = sf.fft2(u0 * mask, norm='ortho')
res['open_area'] = float(mask.mean())
res['energy_ratio_masked_parseval'] = float((np.abs(Em) ** 2).sum() / (np.abs(E) ** 2).sum())
res['energy_ratio_masked_in_window'] = float(Im.sum() / If.sum())
res['eta_signal_window'] = float(If.sum() / 4 / (N * N))   # pad=2 samples carry 4x density
res['r_single_subhologram'] = metrics(I1, T2)
res['r_full_K%d' % K] = metrics(If, T2)
res['r_30pct_K%d' % K] = metrics(Im, T2)
w = T2 > 0.9
res['speckle_contrast_full'] = float(If[w].std() / If[w].mean())
res['speckle_contrast_30pct'] = float(Im[w].std() / Im[w].mean())
# completeness: per-region contrast (left/middle/right thirds) bright vs dark
thirds = []
for s in np.array_split(np.arange(2 * W), 3):
    Tt, It, Mt = T2[:, s], If[:, s], Im[:, s]
    thirds.append(dict(r_full=metrics(It, Tt), r_30=metrics(Mt, Tt)))
res['thirds'] = thirds

# 4. independent check: band-limited angular spectrum propagation through the lens
#    U(z=f) = ASM_f{ u0 * exp(-i pi r^2/(lambda f)) }, 8192^2 grid at pitch P
NP = 8192
xs = (np.arange(N) - N / 2 + 0.5) * P
X, Y = np.meshgrid(xs, xs)
lensed = (u0 * np.exp(-1j * np.pi * (X ** 2 + Y ** 2) / (LAM * F))).astype(np.complex64)
del X, Y
G = np.zeros((NP, NP), np.complex64)
o = (NP - N) // 2
G[o:o + N, o:o + N] = lensed
fx = sf.fftfreq(NP, P)
FX2 = (fx ** 2)[None, :] + (fx ** 2)[:, None]
arg = 1.0 / LAM ** 2 - FX2
Hf = np.where(arg > 0, np.exp(1j * 2 * np.pi * F * np.sqrt(np.maximum(arg, 0))), 0).astype(np.complex64)
flim = 1.0 / (LAM * np.sqrt((2 * F / (NP * P)) ** 2 + 1))      # Matsushima band limit
Hf[(np.abs(fx)[None, :] > flim) | (np.abs(fx)[:, None] > flim)] = 0
del FX2, arg
Uz = sf.ifft2(sf.fft2(G, workers=WORKERS) * Hf, workers=WORKERS)
del G, Hf
Iasm = (np.abs(Uz) ** 2).astype(np.float32)
del Uz
res['asm_grid'] = '%d^2, pitch %.2f um, window %.1f mm, z=f=%.0f mm, band limit %.3g 1/m (Nyquist %.3g)' % (
    NP, P * 1e6, NP * P * 1e3, F * 1e3, flim, 1 / (2 * P))
# FFT prediction of the same (delta-sampled, no pixel envelope) at pad=4 -> pitch lam f/(4 N P)
M = 4 * N
U = np.zeros((M, M), np.complex64); U[:N, :N] = u0
Ef = sf.fftshift(sf.fft2(U, norm='ortho', workers=WORKERS))
del U
hh, ww = 4 * H, 4 * W
ys, xs_ = (M - hh) // 2, (M - ww) // 2
Ifft = np.abs(Ef[ys:ys + hh, xs_:xs_ + ww]) ** 2
del Ef
dxp = LAM * F / (M * P)
yy = (np.arange(hh) - hh / 2) * dxp / P + NP / 2 - 0.5
xx = (np.arange(ww) - ww / 2) * dxp / P + NP / 2 - 0.5
# ASM grid centre is between pixels NP/2-1 and NP/2 -> coordinate NP/2-0.5
YY, XX = np.meshgrid(yy, xx, indexing='ij')
Ia = map_coordinates(Iasm, [YY, XX], order=1)
del Iasm, YY, XX
# compare after 4x4 binning (removes interpolation error of the sub-micron speckle)
b = lambda a: a.reshape(hh // 4, 4, ww // 4, 4).mean((1, 3))
Ia_b, If_b = b(Ia), b(Ifft)
res['asm_vs_fft_r'] = metrics(Ia_b, If_b)
res['asm_vs_fft_r_fullres'] = metrics(Ia, Ifft)
cy, cx = hh // 2, ww // 2
for half in (64, 256, 1024):
    sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))
    res['asm_vs_fft_r_center%d' % (2 * half)] = metrics(Ia[sl], Ifft[sl])
    res['asm_vs_fft_r_center%d_flipxy' % (2 * half)] = metrics(Ia[sl], Ifft[::-1, ::-1][sl])
b16 = lambda a: a.reshape(hh // 16, 16, ww // 16, 16).mean((1, 3))
res['asm_vs_fft_r_bin16'] = metrics(b16(Ia), b16(Ifft))
res['asm_energy_window_ratio'] = float(Ia_b.sum() / (If_b.sum() * (P / dxp) ** 2))

with open(out_txt, 'w') as f:
    json.dump(res, f, indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))

# ---------- figure ----------
def disp(I, ref):
    return np.clip(I / (1.15 * ref), 0, 1) ** (1 / 2.2)

ref = If[T2 > 0.5].mean()
fig = plt.figure(figsize=(25.6, 14.4), dpi=150, facecolor='#0a0c0b')
def ax_at(r, c, title):
    a = fig.add_subplot(2, 4, r * 4 + c + 1)
    a.set_title(title, color='white', fontsize=19, pad=10)
    a.axis('off')
    return a
a = ax_at(0, 0, '① 纯相位全息片 φ(x,y)\n2048×2048，8 bit')
a.imshow(qs[0], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
a = ax_at(0, 1, '② 局部放大 64×64 像素\n（随机分布，无可辨识的图像结构）')
a.imshow(qs[0][992:1056, 992:1056], cmap='gray', vmin=0, vmax=255, interpolation='nearest')
a = fig.add_subplot(2, 4, 3)
a.set_facecolor('#0a0c0b')
a.hist(np.abs(u0).ravel() - 1, bins=41, range=(-1e-15, 1e-15), color='#7dff7d')
a.set_title('③ 振幅 |U₀|−1 直方图（float64）\nstd(A)=%.0f，max||U₀|−1|=%.1e' % (res['amp_std_exact'], res['amp_dev_float64_max']),
            color='white', fontsize=19, pad=10)
a.tick_params(colors='#bbbbbb', labelsize=12)
for s in a.spines.values(): s.set_color('#555555')
a = fig.add_subplot(2, 4, 4); a.axis('off')
txt = ('物理校验（帧 %d，数值模拟）\n\n'
       'λ = 532 nm，像素 3.74 µm，f = 200 mm\n'
       'Parseval 相对误差  %.1e（float64）\n'
       '遮挡 70%%：通光面积 %.4f\n'
       '      焦面总能量比 %.4f\n'
       '信号窗衍射效率 η = %.3f\n'
       '相关 r（单张子片）  %.3f\n'
       '相关 r（%d 张积分，100%%）  %.3f\n'
       '相关 r（%d 张积分，仅 30%%） %.3f\n'
       '散斑对比度 100%% / 30%%  %.2f / %.2f\n'
       '角谱法 vs FFT：中心 0.44 mm 逐点 r = %.3f\n'
       '      全窗 55 µm 分箱 r = %.3f\n'
       '（边缘偏差源于 FFT 模型的傍轴近似）') % (
    fi, res['parseval_rel_err'], res['open_area'], res['energy_ratio_masked_parseval'], res['eta_signal_window'],
    res['r_single_subhologram'], K, res['r_full_K%d' % K], K, res['r_30pct_K%d' % K],
    res['speckle_contrast_full'], res['speckle_contrast_30pct'], res['asm_vs_fft_r_center128'], res['asm_vs_fft_r_bin16'])
a.text(0.0, 0.98, txt, color='white', fontsize=18, va='top', linespacing=1.6, transform=a.transAxes)
a = ax_at(1, 0, '④ 100%% 通光：焦面光强（%d 张积分）' % K)
a.imshow(disp(If, ref), cmap='gray', vmin=0, vmax=1)
a = ax_at(1, 1, '⑤ 遮挡左侧 70% 面积\n剩余 30% 区域通光')
pm = qs[0].astype(np.float32).copy(); pm[:, :int(round(0.7 * N))] = np.nan
cm = plt.get_cmap('gray').copy(); cm.set_bad('black')
a.imshow(pm, cmap=cm, vmin=0, vmax=255, interpolation='nearest')
a = ax_at(1, 2, '⑥ 仅 30%% 通光：焦面光强（同一曝光）\n图像结构完整，能量 %.0f%%，散斑颗粒增大' % (100 * res['energy_ratio_masked_parseval']))
a.imshow(disp(Im, ref), cmap='gray', vmin=0, vmax=1)
a = ax_at(1, 3, '⑦ 交叉验证：带限角谱法（8192² 网格）\n经透镜传播 z = f 的焦面光强（单张子全息片）')
a.imshow(disp(Ia_b, np.percentile(Ia_b, 75)), cmap='gray', vmin=0, vmax=1)
plt.tight_layout(pad=1.5)
fig.savefig(out_jpg, facecolor=fig.get_facecolor(), pil_kwargs=dict(quality=92))
