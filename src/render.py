"""Render the holographic Bad Apple sequence to a 4K intermediate (raw RGB piped to ffmpeg).

usage: render.py START END OUT.mp4 [--demo J0 J1] [--test J]
  demo window (local frame indices) J0..J1: 70% plate slides in (15 frames), holds, slides out.
"""
import sys, os, time, json, subprocess, argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from holo import *

ap = argparse.ArgumentParser()
ap.add_argument('start', type=int)
ap.add_argument('end', type=int)              # exclusive
ap.add_argument('out')
ap.add_argument('--demo', type=int, nargs='*', default=None)   # pairs J0 J1 [J0 J1 ...]
ap.add_argument('--test', type=int, default=None)
ap.add_argument('--K', type=int, default=8)
ap.add_argument('--warm', type=int, default=10)
ap.add_argument('--save', type=int, nargs='*', default=[])   # absolute frame ids to dump holograms
args = ap.parse_args()

K = args.K
FW, FH = 3840, 2160
LW = 960
FONT = os.environ.get('HOLO_FONT_FILE', 'PingFang.ttc')
f_title = ImageFont.truetype(FONT, 62, index=11)
f_big = ImageFont.truetype(FONT, 56, index=7)
f_mid = ImageFont.truetype(FONT, 50, index=7)
f_huge = ImageFont.truetype(FONT, 84, index=11)
PH = 880                     # phase panel size
PX, PY = 40, 130
COV = 0.70
RAMP = 15


def coverage(j):
    if args.demo is None:
        return 0.0
    for j0, j1 in zip(args.demo[0::2], args.demo[1::2]):
        if j0 <= j < j1:
            break
    else:
        return 0.0
    a = min(j - j0 + 1, j1 - j) / RAMP
    a = min(a, 1.0)
    a = 0.5 - 0.5 * np.cos(np.pi * a)          # ease
    return COV * a


def colorize(v):
    """v in [0,1] display value -> 532 nm laser green, highlights toward white."""
    r = 0.30 * v ** 2.2
    g = v
    b = 0.20 * v ** 2.2
    return (np.stack([r, g, b], -1) * 255 + 0.5).clip(0, 255).astype(np.uint8)


idx_dec = (np.arange(PH) * N / PH).astype(int)


def compose(I_show, ref, q0, cov, info):
    v = np.clip(I_show / (1.15 * ref), 0, 1) ** (1 / 2.2)
    frame = np.zeros((FH, FW, 3), np.uint8)
    frame[:, :LW] = (10, 12, 11)
    frame[:, LW:] = colorize(v)
    # phase panel: nearest decimation of the full 2048x2048 hologram, phase -> gray
    ph = q0[np.ix_(idx_dec, idx_dec)]
    frame[PY:PY + PH, PX:PX + PH] = ph[..., None]
    ncut = int(round(cov * N))
    xcut = int(round(cov * PH))
    if xcut > 0:
        frame[PY:PY + PH, PX:PX + xcut] = (0, 0, 0)
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.text((PX, 40), '纯相位全息片 φ(x,y)', font=f_title, fill=(235, 235, 235))
    d.rectangle([PX - 3, PY - 3, PX + PH + 2, PY + PH + 2], outline=(120, 120, 120), width=3)
    if xcut > 0:
        d.rectangle([PX, PY, PX + xcut - 1, PY + PH - 1], outline=(255, 90, 40), width=6)
        if xcut > 300:
            d.text((PX + 40, PY + PH // 2 - 50), '挡板 %d%%' % round(cov * 100), font=f_huge, fill=(255, 110, 60))
    y = PY + PH + 30
    lines = [
        ('振幅 |U₀| ≡ 1（纯相位调制）', f_big, (235, 235, 235)),
        ('λ = 532 nm 相干激光', f_big, (120, 255, 120)),
        ('SLM 2048×2048，像素 3.74 µm', f_mid, (200, 200, 200)),
        ('傅里叶透镜 f = 200 mm，焦面重建', f_mid, (200, 200, 200)),
        ('每帧 %d 张子全息片时间积分' % K, f_mid, (200, 200, 200)),
    ]
    for s, f, c in lines:
        d.text((PX, y), s, font=f, fill=c)
        y += 84 if f is f_big else 76
    y += 20
    on = cov > 0
    d.text((PX, y), '有效通光面积', font=f_big, fill=(235, 235, 235))
    d.text((PX + 370, y - 22), '%d%%' % round((1 - cov) * 100), font=f_huge,
           fill=(255, 110, 60) if on else (120, 255, 120))
    y += 120
    d.text((PX, y), '焦面总能量  %.0f%%' % (info['E'] * 100), font=f_big, fill=(235, 235, 235))
    y += 84
    d.text((PX, y), '与原帧相关 r = %.2f' % info['r'], font=f_big, fill=(235, 235, 235))
    d.text((PX, 1900), '数值模拟：标量衍射，理想纯相位 SLM', font=f_mid, fill=(170, 170, 170))
    d.text((PX, 1980), '曝光以 100% 通光为准，遮挡时不补偿', font=f_mid, fill=(170, 170, 170))
    # main panel tag
    tag = '焦面光强 |U(x′,y′)|²'
    d.rectangle([LW, 0, LW + 640, 190], fill=(0, 0, 0))
    d.text((LW + 40, 50), tag, font=f_big, fill=(235, 235, 235))
    return im


def mask_for(cov):
    if cov <= 0:
        return None
    m = np.ones((N, N), np.float32)
    m[:, :int(round(cov * N))] = 0
    return m


def main():
    frames = range(args.start, args.end)
    if args.test is not None:
        frames = [args.start + args.test]
    us = [None] * K
    rngs = [np.random.default_rng(1000 + k) for k in range(K)]
    proc = None
    if args.test is None:
        proc = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                                 '-s', f'{FW}x{FH}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-preset', 'medium',
                                 '-crf', '10', '-pix_fmt', 'yuv444p', args.out], stdin=subprocess.PIPE)
    log = open(args.out + '.jsonl', 'w')
    T2cache = {}
    t0 = time.time()
    for n, fi in enumerate(frames):
        j = fi - args.start
        T = load_target(fi)
        T2 = load_target(fi, 2 * H, 2 * W)
        cold = us[0] is None or args.test is not None
        qs = []
        for k in range(K):
            if cold:
                q, u = mraf_fast(T, None, 6, 24, rng=rngs[k])
                if args.test is not None:   # emulate steady-state warm chain
                    q, u = mraf_fast(load_target(fi), u, 0, args.warm)
            else:
                q, u = mraf_fast(T, us[k], 0, args.warm)
            us[k] = u
            qs.append(q)
        cov = coverage(j)
        I_full = sum(recon(q, pad=2) for q in qs) / K
        msk = mask_for(cov)
        I_show = I_full if msk is None else sum(recon(q, msk, pad=2) for q in qs) / K
        white = T2 > 0.5
        ref = I_full[white].mean() if white.any() else I_full.max()
        info = dict(frame=fi, cov=cov, E=float(I_show.sum() / I_full.sum()), r=metrics(I_show, T2),
                    r_full=metrics(I_full, T2), ref=float(ref))
        im = compose(I_show, ref, qs[0], cov, info)
        if fi in args.save:
            np.savez_compressed(f'holo_{fi}.npz', q=np.stack(qs))
        if proc:
            proc.stdin.write(im.tobytes())
        else:
            im.save(f'test_{fi}.png')
        log.write(json.dumps(info) + '\n'); log.flush()
        el = time.time() - t0
        print(f'{fi} j={j} cov={cov:.2f} r={info["r"]:.3f} E={info["E"]:.3f} {el/(n+1):.1f}s/f', flush=True)
    if proc:
        proc.stdin.close(); proc.wait()
    print('RUNEND', flush=True)


main()
