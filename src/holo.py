"""Pure-phase CGH core: MRAF/GS in a 2f (lens Fourier) setup.

Physical model
  SLM: N x N phase-only pixels, pitch P, 8-bit phase levels, U0 = exp(i*phi), |U0| == 1.
  Lens focal length F; focal-plane field U(x',y') = FT{U0}(x'/(lambda F), y'/(lambda F))
  (Fraunhofer / Fresnel single-FFT form). Square pixels with 100% fill factor give a
  sinc envelope on the focal-plane field; it is pre-compensated in the target.
"""
import os
import numpy as np
import scipy.fft as sf
from PIL import Image

LAM = 532e-9
P = 3.74e-6
N = 2048
F = 0.200
H, W = 1080, 1440          # signal region in the N-grid (focal-plane samples)
WORKERS = int(os.environ.get('HOLO_THREADS', '8'))
SIL = os.environ.get('BA_FRAMES', 'frames/s_%04d.png')   # 664x498 silhouette PNGs, 0-based index

c64 = np.complex64
y0, x0 = (N - H) // 2, (N - W) // 2
SR = (slice(y0, y0 + H), slice(x0, x0 + W))


def sinc_env(n, h, w):
    """Focal-plane amplitude envelope of a 100%-fill square pixel, on an n-point grid
    whose full width corresponds to spatial frequency 1/P."""
    fy = (np.arange(h) - h / 2 + 0.5) / n
    fx = (np.arange(w) - w / 2 + 0.5) / n
    return np.outer(np.sinc(fy), np.sinc(fx)).astype(np.float32)


ENV_N = sinc_env(N, H, W)


def load_target(idx, h=H, w=W):
    im = Image.open(SIL % idx).convert('L').resize((w, h), Image.LANCZOS)
    t = np.asarray(im, np.float32) / 255.0
    return np.clip(t, 0, 1)


def fwd(u):
    return sf.fftshift(sf.fft2(u, norm='ortho', workers=WORKERS))


def inv(e):
    return sf.ifft2(sf.ifftshift(e), norm='ortho', workers=WORKERS)


def mraf(target_I, phi0=None, n_gs=8, n_mraf=30, m=0.55, rng=None):
    """Return 8-bit phase (uint8, level k -> phase 2*pi*k/256)."""
    rng = rng or np.random.default_rng()
    A = np.sqrt(target_I) / ENV_N
    A *= np.sqrt(N * N / (A ** 2).sum())      # target holds full energy
    if phi0 is None:
        phi = rng.uniform(0, 2 * np.pi, (N, N)).astype(np.float32)
    else:
        phi = phi0.astype(np.float32)
    for it in range(n_gs + n_mraf):
        E = fwd(np.exp(1j * phi).astype(c64))
        ph_sr = np.angle(E[SR])
        if it < n_gs:
            E[:] = 0
            E[SR] = A * np.exp(1j * ph_sr)
        else:
            E *= (1 - m)
            E[SR] = m * A * np.exp(1j * ph_sr)
        phi = np.angle(inv(E)).astype(np.float32)
    q = np.round(np.mod(phi, 2 * np.pi) / (2 * np.pi) * 256).astype(np.int64) % 256
    return q.astype(np.uint8)


def phase_of(q):
    return q.astype(np.float32) * (2 * np.pi / 256)


def recon(q, mask=None, pad=2):
    """Focal-plane intensity in the signal region, sampled with zero-padding factor `pad`
    (pad=2 -> 2880x2160 native samples), including the pixel sinc envelope.
    Intensity in units where the unmasked total power = N*N (sum |U0|^2)."""
    u = np.exp(1j * phase_of(q)).astype(c64)
    if mask is not None:
        u *= mask
    M = N * pad
    U = np.zeros((M, M), c64)
    U[:N, :N] = u
    E = sf.fftshift(sf.fft2(U, norm='ortho', workers=WORKERS))
    # ortho at size M: sum|E|^2 = sum|u|^2; per-sample intensity scaled so that the
    # density matches the N-grid (multiply by pad^2)
    hh, ww = H * pad, W * pad
    ys, xs = (M - hh) // 2, (M - ww) // 2
    Es = E[ys:ys + hh, xs:xs + ww] * sinc_env(M, hh, ww)
    return (np.abs(Es) ** 2) * (pad * pad)


def metrics(I, T):
    a = I.ravel() - I.mean()
    b = T.ravel() - T.mean()
    r = float(a @ b / np.sqrt((a @ a) * (b @ b)))
    return r


import numexpr as ne
ne.set_num_threads(WORKERS)


def mraf_fast(target_I, u0=None, n_gs=6, n_mraf=24, m=0.55, rng=None):
    """Same algorithm as mraf() but trig-free (projection u/|u|), complex64, multithreaded.
    u0: previous unit-modulus hologram for warm start. Returns (q uint8, u complex64)."""
    rng = rng or np.random.default_rng()
    A = (np.sqrt(target_I) / ENV_N).astype(np.float32)
    A *= np.float32(np.sqrt(N * N / (A.astype(np.float64) ** 2).sum()))
    mA = (m * A).astype(np.float32)
    if u0 is None:
        u = np.exp(1j * rng.uniform(0, 2 * np.pi, (N, N))).astype(c64)
    else:
        u = u0
    keep = np.float32(1 - m)
    for it in range(n_gs + n_mraf):
        E = fwd(u)
        Es = E[SR]
        if it < n_gs:
            Es = ne.evaluate('A*Es/(abs(Es)+1e-12)')
            E = np.zeros_like(E)
            E[SR] = Es
        else:
            Es = ne.evaluate('mA*Es/(abs(Es)+1e-12)')
            E = ne.evaluate('E*keep')
            E[SR] = Es
        h = inv(E)
        u = ne.evaluate('h/(abs(h)+1e-30)').astype(c64)
    phi = np.angle(u)
    q = (np.round(np.mod(phi, 2 * np.pi) / (2 * np.pi) * 256).astype(np.int64) % 256).astype(np.uint8)
    return q, u
