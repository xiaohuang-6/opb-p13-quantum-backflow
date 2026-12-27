"""Completely independent exact-rational whole-line Arb verifier (no Gamma, no Cauchy).

Computes z^{1/2}(eta) directly from its rotated-ray Laplace integral:
    z^{1/2}(eta) = (2 * e^{-i*pi/4} * (1 + i*sign) / sqrt(pi))
                   * int_0^inf u * exp(i*eta*(1+i*sign)*u^2) / sqrt(sinh(2*(1+i*sign)*u^2)) du
using outward-rounded Gauss-Legendre quadrature on geometric panels with exact Bernstein-ellipse
enclosures (guaranteeing Re((1+i*sign)*z^2) >= u_min > 0 on every panel) and branch-cut-safe
exponential form for t >= 0.5.

Optional --workers N parallelizes across independent frequency levels deterministically.
"""
import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from flint import acb, arb, arb_poly, ctx

import verify_exact_final as V


def build_quad_half(sign, pi, root2, order=40, u_max=11, tip_pow=88):
    im = acb(0, 1)
    ray = 1 + sign * im
    pref = 2 * acb(1, -1) / root2 * ray / pi.sqrt()
    rule = [arb.legendre_p_root(order, i, weight=True) for i in range(order)]
    ep = Fraction(1, 2**tip_pow)
    u_tip = arb(1) / 2**tip_pow
    err = abs(pref) * u_tip / (2 * root2 * arb("0.99")).sqrt()
    if not u_max >= 5:
        raise ValueError('u_max must be >= 5')
    err += abs(pref) * (-arb(u_max)**2).exp()
    left = u_tip
    samples = []
    while ep < u_max:
        ep = min(Fraction(u_max), ep * Fraction(5, 4))
        right = arb(ep.numerator) / ep.denominator
        mid = (left + right) / 2
        half = (right - left) / 2
        ratio = 2 * half / mid
        rho = 1 / ratio
        rx = half * (rho + ratio) / 2
        ry = half * (rho - ratio) / 2
        xmin = mid - rx
        xmax_e = mid + rx
        if not (xmin > ry):
            raise ArithmeticError('ellipse too wide for Re(ray*z^2) > 0')
        u_min = xmin**2 - ry**2 - 2 * xmin * ry
        if not u_min > 0:
            raise ArithmeticError(f'u_min <= 0 on [{left}, {right}]: {u_min}')
        M_ell = abs(pref) * (xmax_e**2 + ry**2).sqrt() / (2 * u_min).sinh().sqrt()
        err += 4 * half * M_ell * ratio**(2 * order) / (1 - ratio**2)
        for p, wt in rule:
            u = mid + half * p
            t = u * u
            w = 2 * ray * t
            # Branch-cut-safe: for t < 0.5, |Im(w)| < 1 < pi/2; for t >= 0.5, |exp(-2w)| <= e^{-2} < 1.
            if t < arb("0.5"):
                coeff = pref * half * wt * u / w.sinh().sqrt()
            else:
                coeff = pref * half * wt * u * root2 * (-w / 2).exp() / (1 - (-2 * w).exp()).sqrt()
            samples.append((t, coeff))
        left = right
    samples.sort(key=lambda item: item[0].mid())
    m = len(samples)
    mags = [abs(c) for _, c in samples]
    t_lo = [arb(0)] * m
    suf_mag = [arb(0)] * m
    ct = arb('inf')
    cm = arb(0)
    for i in range(m - 1, -1, -1):
        ct = min(ct, samples[i][0].lower())
        cm += mags[i]
        t_lo[i] = ct
        suf_mag[i] = cm
    return samples, mags, t_lo, suf_mag, err


def h_poly_ray(samples, mags, t_lo, suf_mag, error, sign, mid, half, degree, root2, xmax_c):
    real = [arb(0)] * degree
    imag = [arb(0)] * degree
    direction = -1 + sign * acb(0, 1)
    left = mid - half
    fact = math.factorial(degree)
    for i in range(len(samples)):
        if left * t_lo[i] > xmax_c:
            error += suf_mag[i] * (-left * t_lo[i]).exp()
            break
        t, coeff = samples[i]
        mag = mags[i]
        if left * t > xmax_c:
            error += mag * (-left * t).exp()
            continue
        error += mag * (-left * t).exp() * (root2 * t * half)**degree / fact
        term = (direction * (t * mid)).exp()
        step = direction * (t * half)
        for k in range(degree):
            prod = term * coeff
            real[k] += prod.real
            imag[k] += prod.imag
            term = term * step / (k + 1)
    real[0] += V.ball(error)
    imag[0] += V.ball(error)
    return arb_poly(real), arb_poly(imag)


_R = {}


def _init_r(path, target, sign, bits, order_c, order_h, degree, panels, xmax_c, tip_pow, tip_pow_h, u_max):
    ctx.prec = bits
    pi = arb.pi()
    root2 = arb(2).sqrt()
    _, gam, c0, w, pairs = V.load_witness(path)
    U = arb(target)
    sc, mc, tlo_c, sm_c, qerr_c = V.build_quad_c(sign, pairs, c0, pi, root2, order_c, xmax_c, tip_pow=tip_pow)
    sh, mh, tlo_h, sm_h, qerr_h = build_quad_half(sign, pi, root2, order=order_h, u_max=u_max, tip_pow=tip_pow_h)
    _R.update(dict(sign=sign, bits=bits, degree=degree, panels=panels, xmax_c=xmax_c,
                   pi=pi, root2=root2, one=arb_poly([1]), gam=gam, c0=c0, w=w, pairs=pairs, U=U,
                   sc=sc, mc=mc, tlo_c=tlo_c, sm_c=sm_c, qerr_c=qerr_c,
                   sh=sh, mh=mh, tlo_h=tlo_h, sm_h=sm_h, qerr_h=qerr_h))


def _check_subinterval_r(s_mid, half, level, idx, split_depth=0):
    g = _R
    sign = g['sign']
    zR_c, zI_c = V.offdiag_c(g['sc'], g['mc'], g['tlo_c'], g['sm_c'], g['qerr_c'],
                             sign, s_mid, half, g['gam'], g['degree'], g['root2'], g['xmax_c'])
    zR_h, zI_h = h_poly_ray(g['sh'], g['mh'], g['tlo_h'], g['sm_h'], g['qerr_h'],
                            sign, s_mid, half, g['degree'], g['root2'], g['xmax_c'])
    zR = zR_c + zR_h * g['w']
    zI = zI_c + zI_h * g['w']
    decay = V.exponential(g['pi'], s_mid, half, g['degree'])
    norm = g['one'] + decay
    first = g['one'] if sign > 0 else decay
    first_poly = first + norm * g['U']
    last = first * g['c0'] + norm * (zR_h * (2 * g['w']))
    for th, cj in g['pairs']:
        last -= V.exponential(g['pi'] / 2 - sign * th, s_mid, half, g['degree']) * cj
    det = first_poly * (last + norm * g['U']) - norm**2 * (zR**2 + zI**2)
    try:
        _, f_flr = V.positive(first_poly, ctx_label=f'first:ray:sign={sign:+d},lvl={level},idx={idx}')
        cnt, flr = V.positive(det, ctx_label=f'ray:sign={sign:+d},lvl={level},idx={idx},eta={float((sign*s_mid).mid()):.6g}')
        return cnt, f_flr, flr
    except ArithmeticError:
        if split_depth >= 6 or det(arb(0)) < 0:
            raise
        h2 = half / 2
        c1, f1, d1 = _check_subinterval_r(s_mid - h2, h2, level, idx, split_depth + 1)
        c2, f2, d2 = _check_subinterval_r(s_mid + h2, h2, level, idx, split_depth + 1)
        return c1 + c2, min(f1, f2), min(d1, d2)


def _eval_level_r(level):
    g = _R
    ctx.prec = g['bits']
    panels = g['panels']
    half = arb(2)**level / (2 * panels)
    min_det = arb(1)
    min_first = arb(1)
    intervals = 0
    for idx in range(panels):
        s_mid = (2 * panels + 1 + 2 * idx) * half - 1
        cnt, f_flr, flr = _check_subinterval_r(s_mid, half, level, idx)
        min_first = min(min_first, f_flr)
        min_det = min(min_det, flr)
        intervals += cnt
    return level, intervals, str(min_first), str(min_det)


def verify_ray(path, target, sign, *, bits=320, order_c=44, order_h=38, degree=28,
               limit=36, panels=12, xmax_c=112, tip_pow=128, tip_pow_h=88, u_max=11,
               workers=1, verbose=True):
    ctx.prec = bits
    pi = arb.pi()
    root2 = arb(2).sqrt()
    raw, gam, c0, w, pairs = V.load_witness(path)
    U = arb(target)
    if not U > 0:
        raise ValueError('target <= 0')
    E = arb(2)**limit - 1
    tail_info = V.verify_tail_neg(U, gam, c0, w, pairs, E, pi, root2) if sign < 0 else V.verify_tail_pos(U, gam, c0, w, pairs, E, pi, root2)
    if verbose:
        print(f'[ray sign={sign:+d}] tail OK at E={2**limit - 1}', flush=True)
    if workers <= 1:
        _init_r(path, target, sign, bits, order_c, order_h, degree, panels, xmax_c, tip_pow, tip_pow_h, u_max)
        qerr_c, qerr_h = _R['qerr_c'], _R['qerr_h']
        if verbose:
            print(f'[ray sign={sign:+d}] quad_c: n={len(_R["sc"])} err={float(qerr_c.upper()):.3e} | quad_h: n={len(_R["sh"])} err={float(qerr_h.upper()):.3e}', flush=True)
        rows = [_eval_level_r(lvl) for lvl in range(limit)]
    else:
        sc, _, _, _, qerr_c = V.build_quad_c(sign, pairs, c0, pi, root2, order_c, xmax_c, tip_pow=tip_pow)
        sh, _, _, _, qerr_h = build_quad_half(sign, pi, root2, order=order_h, u_max=u_max, tip_pow=tip_pow_h)
        if verbose:
            print(f'[ray sign={sign:+d}] quad_c: n={len(sc)} err={float(qerr_c.upper()):.3e} | quad_h: n={len(sh)} err={float(qerr_h.upper()):.3e} workers={workers}', flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_r,
                                 initargs=(path, target, sign, bits, order_c, order_h, degree, panels, xmax_c, tip_pow, tip_pow_h, u_max)) as ex:
            rows = sorted(ex.map(_eval_level_r, range(limit)), key=lambda r: r[0])
    intervals = sum(r[1] for r in rows)
    min_first = min(arb(r[2]) for r in rows)
    minimum = min(arb(r[3]) for r in rows)
    if verbose:
        print(f'[ray sign={sign:+d}] PASS: intervals={intervals} min_first={float(min_first.lower()):.4e} min_det={float(minimum.lower()):.4e}', flush=True)
    return dict(verifier='independent_rotated_ray_no_gamma_no_cauchy',
                sign=sign, upper=target, bits=bits, order_c=order_c, order_h=order_h,
                degree=degree, limit=limit, panels=panels, xmax_c=xmax_c,
                tip_pow=tip_pow, tip_pow_h=tip_pow_h, u_max=u_max,
                extent=2**limit - 1,
                sha256=hashlib.sha256(raw).hexdigest(),
                source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                tail=tail_info, quadrature_error_c=str(qerr_c), quadrature_error_h=str(qerr_h),
                intervals=intervals, finite_first_minor_floor=str(min_first),
                finite_scaled_determinant_floor=str(minimum))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('witness')
    ap.add_argument('target')
    ap.add_argument('config', nargs='?', default='{}')
    ap.add_argument('output', nargs='?', default=None)
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    cfg = json.loads(args.config)
    res = [verify_ray(args.witness, args.target, sgn, workers=args.workers, **cfg) for sgn in (-1, 1)]
    out = json.dumps(res, indent=2) + '\n'
    if args.output:
        Path(args.output).write_text(out)
    print(out)
