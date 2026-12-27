"""Exact-rational whole-line python-flint Arb verifier for:
    A + c_0 B_0 + w P_{1/2} + sum_{j=1}^K c_j (C_{theta_j} - B_0)/sin(theta_j) + gamma Pi + U I > 0
    (equivalently A + b_0 B_0 + w P_{1/2} + sum_{j=1}^K c_j C_{theta_j}/sin(theta_j) + gamma Pi + U I > 0,
     with b_0 = c_0 - sum_{j=1}^K c_j/sin(theta_j))
for ALL real Mellin frequencies eta in (-inf, +inf).

Supports BOTH exact decimal-string witnesses (fractions.Fraction -> exact rational -> Arb ball)
and IEEE-754 binary64 witnesses (float.as_integer_ratio() -> exact dyadic -> Arb ball).
Zero floating-point rounding is ever used to decide any inequality.

Optional --workers N parallelizes across independent frequency levels; results are sorted by level
so the emitted receipt JSON is deterministic and byte-identical for any N >= 1.
"""
import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path
from flint import acb, arb, arb_poly, ctx


def to_exact_arb(val):
    if isinstance(val, str):
        if '[' in val or '+/-' in val:
            raise ValueError(f'witness must contain exact numbers or decimal strings, got {val!r}')
        f = Fraction(val)
        return arb(f.numerator) / arb(f.denominator)
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f'nonfinite witness value: {val!r}')
    num, den = float(val).as_integer_ratio()
    return arb(num) / arb(den)


def ball(error):
    if not error.is_finite() or not error >= 0:
        raise ArithmeticError(f'invalid radius: {error}')
    return arb(0, error.upper())


def load_witness(path):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if 'terms_exact' in data:
        gam = to_exact_arb(data['gamma_exact'])
        c0 = to_exact_arb(data['c0_exact'])
        w = to_exact_arb(data['w05_exact'])
        pairs = [(to_exact_arb(t), to_exact_arb(cj)) for t, cj in data['terms_exact']]
    else:
        gam = to_exact_arb(data['gamma'])
        c0 = to_exact_arb(data['c'][0])
        w = to_exact_arb(data['c'][-1])
        pairs = [(to_exact_arb(t), to_exact_arb(cj)) for t, cj in zip(data['theta'][1:], data['c'][1:-1])]
    pi = arb.pi()
    if not all(0 < th < pi / 2 for th, _ in pairs):
        raise ValueError('theta outside (0, pi/2)')
    return raw, gam, c0, w, pairs


def verify_tail_neg(U, gam, c0, w, pairs, E, pi, root2):
    """Exact proof of (d0(-s)+U)(D(-s)+U) - |Z(-s)|^2 > 0 (and d0(-s)+U > 0) for ALL s >= E."""
    s_th = sum((abs(cj) for _, cj in pairs), arb(0))
    b0 = c0 - sum((cj / th.sin() for th, cj in pairs), arb(0))
    th_min = min(th for th, _ in pairs) if pairs else pi / 2
    A1 = (1 + b0) / (2 * pi)
    # 3x integration by parts on g(t) = csch(t+i*th):
    # g(0)=-i/a, g'(0)=cos(th)/a^2, g''=g+2g^3, g'''=-cosh*(1/sinh^2 + 6/sinh^4), a=sin(th).
    # Note: g'(0)/(is)^2 contributes +A2/s^2 to Re Z(-s) where A2 = sum cj*cos(th)/(2*pi*sin(th)^2).
    A2 = sum((cj * th.cos() / (2 * pi * th.sin()**2) for th, cj in pairs), arb(0))
    R2 = abs(A2)
    K3 = sum((abs(cj) * ((2 + 3 * pi / 2) / th.sin()**3 + pi / (2 * th.sin())) for th, cj in pairs), arb(0))
    # |r0(s)| <= 4/s^3 for all s > 0 (3x IBP on 1/cosh gives <= 2.545/(2*pi*s^3) < 0.41/s^3)
    R1 = 4 * abs(1 + c0) + K3 / (2 * pi)
    # |z^{1/2}(-s) + i/sqrt(2*s)| <= 0.863/s^{5/2} + 2.054*exp(-s/4)/s <= 3/s^{5/2} when 3*E^{3/2}*exp(-E/4) <= 1
    if not (3 * E**(arb(3) / 2) * (-E / 4).exp() <= 1):
        raise ArithmeticError('E too small for P_{1/2} tail absorption')
    R_h = 3 * abs(w)
    delta_D = abs(c0) * (-pi * E).exp() + 4 * abs(w) * (-pi * E / 2).exp() + s_th * (-(pi / 2 + th_min) * E).exp()
    eps_R = 2 * abs(w) * (-pi * E / 2).exp()
    eps_I = (abs(1 - c0) * (-pi * E / 2).exp() + s_th * (-th_min * E).exp()) / 2
    tE = arb(1) / E
    if not (gam >= 0 and A1 > 0 and gam - A1 * tE - R2 * tE**2 - R1 * tE**3 - eps_R > 0 and U > gam):
        raise ArithmeticError(f'neg tail sign check failed: gam={gam}, U={U}, A1={A1}, A2={A2}')
    const_margin = U * (U - delta_D) - gam**2 - 2 * gam * eps_R - eps_R**2 - eps_I**2
    const_margin -= root2 * abs(w) * eps_I * tE.sqrt() + 2 * R_h * eps_I * tE**(arb(5) / 2)
    lin_coeff = 2 * gam * A1 - w**2 / 2
    rem_E = R2 * tE + R1 * tE**2
    lin_loss = A1**2 * tE + 2 * (gam + eps_R) * rem_E + rem_E**2 * tE + root2 * abs(w) * R_h * tE**2 + R_h**2 * tE**4
    lin_net = lin_coeff - lin_loss
    if not (const_margin > 0 and lin_net > 0 and U - delta_D > 0):
        raise ArithmeticError(f'neg tail failed at E={E}: const={const_margin}, lin_coeff={lin_coeff}, lin_net={lin_net}')
    return dict(const_margin=str(const_margin), lin_coeff=str(lin_coeff), lin_net=str(lin_net),
                A1=str(A1), A2=str(A2), R1=str(R1), K3=str(K3), delta_D=str(delta_D), eps_R=str(eps_R), eps_I=str(eps_I))


def verify_tail_pos(U, gam, c0, w, pairs, E, pi, root2):
    """Exact proof of (d0(+s)+U)(D(+s)+U) - |Z(+s)|^2 > 0 (and d0(+s)+U > 0) for ALL s >= E."""
    tE = arb(1) / E
    if not (3 * E**(arb(3) / 2) * (-E / 4).exp() <= 1 and root2 * E**2 > 6):
        raise ArithmeticError('E too small for pos tail')
    a_low = 1 - (-pi * E).exp()
    d_h_low = arb(0) if w >= 0 else w * (root2 * tE.sqrt() + 6 * tE**(arb(5) / 2))
    d_low = c0 * a_low + d_h_low - abs(c0) * (-pi * E).exp() - sum((abs(cj) * (-(pi / 2 - th) * E).exp() for th, cj in pairs), arb(0))
    L_c = root2 * (1 + abs(c0) + sum((abs(cj) / th.sin() for th, cj in pairs), arb(0))) / pi
    z_up = abs(gam) + L_c * tE + abs(w) * (tE.sqrt() / root2 + 3 * tE**(arb(5) / 2))
    tail = (a_low + U) * (d_low + U) - z_up**2
    if not (a_low + U > 0 and d_low + U > 0 and tail > 0):
        raise ArithmeticError(f'pos tail failed: a_low={a_low}, d_low={d_low}, z_up={z_up}, tail={tail}')
    return dict(a_low=str(a_low), d_low=str(d_low), z_up=str(z_up), tail=str(tail))


def build_quad_c(sign, pairs, c0, pi, root2, order, xmax, tip_pow=96):
    im = acb(0, 1)
    ray = 1 + sign * im
    rule = [arb.legendre_p_root(order, i, weight=True) for i in range(order)]
    ep = Fraction(1, 2**tip_pow)
    left = arb(1) / 2**tip_pow
    mass_s = sum((abs(cj) / th.sin() for th, cj in pairs), arb(0))
    L_c = root2 * (1 + abs(c0) + mass_s) / pi
    mass_raw = 1 + abs(c0) + sum((abs(cj) for _, cj in pairs), arb(0))
    error = L_c * (left + 2 * (-arb(xmax)).exp())
    samples = []
    while ep < xmax:
        ep = min(Fraction(xmax), ep * 3 / 2)
        right = arb(ep.numerator) / ep.denominator
        mid = (left + right) / 2
        half = (right - left) / 2
        ratio = 2 * half / mid
        # Exact Bernstein-ellipse bound on E_{1/ratio}: Re(ray*z) >= mid - half/ratio = mid/2.
        M_ell = mass_raw / (root2 * pi * (mid / 2).sinh())
        error += 4 * half * M_ell * ratio**(2 * order) / (1 - ratio**2)
        for p, wt in rule:
            pos = mid + half * p
            tp = ray * pos
            factor = ray * half * wt / (2 * pi)
            base = -im * factor / tp.cosh()
            mix = c0 * base - factor * sum((cj / (tp + im * th).sinh() for th, cj in pairs), acb(0))
            samples.append((pos, base, mix))
        left = right
    samples.sort(key=lambda item: item[0].mid())
    m = len(samples)
    mags = [abs(b) + abs(mx) for _, b, mx in samples]
    pos_lo = [arb(0)] * m
    suf_mag = [arb(0)] * m
    cur_pos = arb('inf')
    cur_mag = arb(0)
    for i in range(m - 1, -1, -1):
        p_i = samples[i][0].lower()
        cur_pos = min(cur_pos, p_i)
        cur_mag += mags[i]
        pos_lo[i] = cur_pos
        suf_mag[i] = cur_mag
    return samples, mags, pos_lo, suf_mag, error


def h_poly_cauchy(c, H, degree, pi, im, m_pts=112, n_arc=56, r_eval_frac="0.4", r_bd_frac="0.8"):
    absH = abs(H)
    dist = (c**2 + 1).sqrt()
    R_eval = dist * arb(r_eval_frac)
    R_bd = dist * arb(r_bd_frac)
    if not (absH / R_eval <= arb("0.5")):
        raise ArithmeticError(f'absH / R_eval > 0.5 at c={c}, H={H}')
    M_max = arb(0)
    pref = acb(1, -1) / 4
    half_arc = pi / n_arc
    for m in range(n_arc):
        th = (2 * m + 1) * half_arc + ball(half_arc)
        z = c + R_bd * (im * th).exp()
        val = pref * ((1 - im * z) / 4).gamma() / ((3 - im * z) / 4).gamma()
        M_max = max(M_max, abs(val).upper())
    if not M_max.is_finite():
        raise ArithmeticError('M_max nonfinite')
    gvals = []
    for m in range(m_pts):
        th = 2 * pi * m / m_pts
        z = c + R_eval * (im * th).exp()
        gvals.append(pref * ((1 - im * z) / 4).gamma() / ((3 - im * z) / 4).gamma())
    ratio_eb = R_eval / R_bd
    alias_tail = M_max * ratio_eb**m_pts / (1 - ratio_eb**m_pts)
    hr = H / R_eval
    hbd = absH / R_bd
    coeffs = []
    for k in range(degree):
        ak = sum((gvals[m] * (-2 * pi * im * k * m / m_pts).exp() for m in range(m_pts)), acb(0)) / m_pts
        ak_err = hbd**k * alias_tail
        coeffs.append(ak * hr**k + acb(ball(ak_err), ball(ak_err)))
    tail_err = M_max * hbd**degree / (1 - hbd)
    coeffs[0] += acb(ball(tail_err), ball(tail_err))
    return arb_poly([v.real for v in coeffs]), arb_poly([v.imag for v in coeffs])


def offdiag_c(samples, mags, pos_lo, suf_mag, error, sign, mid, half, gam, degree, root2, xmax_c):
    real = [gam] + [arb(0)] * (degree - 1)
    imag = [arb(0)] * degree
    direction = -1 + sign * acb(0, 1)
    left = mid - half
    fact = math.factorial(degree)
    for i in range(len(samples)):
        if left * pos_lo[i] > xmax_c:
            error += suf_mag[i] * (-left * pos_lo[i]).exp()
            break
        pos, base, mix = samples[i]
        mag = mags[i]
        if left * pos > xmax_c:
            error += mag * (-left * pos).exp()
            continue
        error += mag * (-left * pos).exp() * (root2 * pos * half)**degree / fact
        term = (direction * (pos * mid)).exp()
        step = direction * (pos * half)
        plus, minus = mix + base, mix - base
        for k in range(degree):
            real[k] += (term * plus).real
            imag[k] += (term * minus).imag
            term = term * step / (k + 1)
    real[0] += ball(error)
    imag[0] += ball(error)
    return arb_poly(real), arb_poly(imag)


def exponential(rate, mid, half, degree):
    if not rate > 0:
        raise ArithmeticError('rate <= 0')
    coeff = [(-rate * mid).exp()]
    for k in range(1, degree):
        coeff.append(-coeff[-1] * rate * half / k)
    coeff[0] += ball((-rate * (mid - half)).exp() * (rate * half)**degree / math.factorial(degree))
    return arb_poly(coeff)


def positive(poly, mid=arb(0), half=arb(1), depth=0, ctx_label=''):
    value = poly(mid + ball(half))
    if value > 0:
        return 1, value.lower()
    if depth >= 28 or value < 0:
        raise ArithmeticError(f'[{ctx_label}] nonpositive at mid={mid}, half={half}, depth={depth}, value={value}, center={poly(mid)}')
    l_cnt, l_low = positive(poly, mid - half / 2, half / 2, depth + 1, ctx_label)
    r_cnt, r_low = positive(poly, mid + half / 2, half / 2, depth + 1, ctx_label)
    return l_cnt + r_cnt, min(l_low, r_low)


_W = {}


def _init_w(path, target, sign, bits, order_c, degree, panels, xmax_c, tip_pow, m_pts, n_arc):
    ctx.prec = bits
    pi = arb.pi()
    im = acb(0, 1)
    root2 = arb(2).sqrt()
    _, gam, c0, w, pairs = load_witness(path)
    U = arb(target)
    samples, mags, pos_lo, suf_mag, qerr = build_quad_c(sign, pairs, c0, pi, root2, order_c, xmax_c, tip_pow=tip_pow)
    _W.update(dict(sign=sign, bits=bits, degree=degree, panels=panels, xmax_c=xmax_c,
                   m_pts=m_pts, n_arc=n_arc, pi=pi, im=im, root2=root2, one=arb_poly([1]),
                   gam=gam, c0=c0, w=w, pairs=pairs, U=U,
                   samples=samples, mags=mags, pos_lo=pos_lo, suf_mag=suf_mag, qerr=qerr))


def _check_subinterval(s_mid, half, level, idx, split_depth=0):
    g = _W
    sign = g['sign']
    eta_mid = sign * s_mid
    zR_c, zI_c = offdiag_c(g['samples'], g['mags'], g['pos_lo'], g['suf_mag'], g['qerr'],
                           sign, s_mid, half, g['gam'], g['degree'], g['root2'], g['xmax_c'])
    zR_h, zI_h = h_poly_cauchy(eta_mid, sign * half, g['degree'], g['pi'], g['im'],
                               m_pts=g['m_pts'], n_arc=g['n_arc'])
    zR = zR_c + zR_h * g['w']
    zI = zI_c + zI_h * g['w']
    decay = exponential(g['pi'], s_mid, half, g['degree'])
    norm = g['one'] + decay
    first = g['one'] if sign > 0 else decay
    first_poly = first + norm * g['U']
    last = first * g['c0'] + norm * (zR_h * (2 * g['w']))
    for th, cj in g['pairs']:
        last -= exponential(g['pi'] / 2 - sign * th, s_mid, half, g['degree']) * cj
    det = first_poly * (last + norm * g['U']) - norm**2 * (zR**2 + zI**2)
    try:
        _, f_flr = positive(first_poly, ctx_label=f'first:sign={sign:+d},lvl={level},idx={idx}')
        cnt, flr = positive(det, ctx_label=f'sign={sign:+d},lvl={level},idx={idx},eta={float(eta_mid.mid()):.6g},H={float(half.mid()):.4g}')
        return cnt, f_flr, flr
    except ArithmeticError:
        # Adaptive exact domain split: if the Taylor remainder ball is too wide at center > 0,
        # re-expand on the two exact halves [s_mid-half, s_mid] and [s_mid, s_mid+half].
        # Only reject if split_depth >= 6 or a point strictly proves det < 0.
        if split_depth >= 6 or det(arb(0)) < 0:
            raise
        h2 = half / 2
        c1, f1, d1 = _check_subinterval(s_mid - h2, h2, level, idx, split_depth + 1)
        c2, f2, d2 = _check_subinterval(s_mid + h2, h2, level, idx, split_depth + 1)
        return c1 + c2, min(f1, f2), min(d1, d2)


def _eval_level(level):
    g = _W
    ctx.prec = g['bits']
    panels = g['panels']
    half = arb(2)**level / (2 * panels)
    min_det = arb(1)
    min_first = arb(1)
    intervals = 0
    for idx in range(panels):
        s_mid = (2 * panels + 1 + 2 * idx) * half - 1
        cnt, f_flr, flr = _check_subinterval(s_mid, half, level, idx)
        min_first = min(min_first, f_flr)
        min_det = min(min_det, flr)
        intervals += cnt
    return level, intervals, str(min_first), str(min_det)


def verify(path, target, sign, *, bits=256, order_c=40, degree=24, limit=28, panels=8,
           xmax_c=96, tip_pow=96, m_pts=112, n_arc=56, workers=1, verbose=True):
    ctx.prec = bits
    pi = arb.pi()
    root2 = arb(2).sqrt()
    raw, gam, c0, w, pairs = load_witness(path)
    U = arb(target)
    if not U > 0:
        raise ValueError('target <= 0')
    E = arb(2)**limit - 1
    tail_info = verify_tail_neg(U, gam, c0, w, pairs, E, pi, root2) if sign < 0 else verify_tail_pos(U, gam, c0, w, pairs, E, pi, root2)
    if verbose:
        print(f'[sign={sign:+d}] tail OK at E={2**limit - 1}', flush=True)
    if workers <= 1:
        _init_w(path, target, sign, bits, order_c, degree, panels, xmax_c, tip_pow, m_pts, n_arc)
        qerr = _W['qerr']
        if verbose:
            print(f'[sign={sign:+d}] quad OK: nodes={len(_W["samples"])}, err={float(qerr.upper()):.3e}', flush=True)
        rows = [_eval_level(lvl) for lvl in range(limit)]
    else:
        samples, _, _, _, qerr = build_quad_c(sign, pairs, c0, pi, root2, order_c, xmax_c, tip_pow=tip_pow)
        if verbose:
            print(f'[sign={sign:+d}] quad OK: nodes={len(samples)}, err={float(qerr.upper()):.3e}, workers={workers}', flush=True)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_w,
                                 initargs=(path, target, sign, bits, order_c, degree, panels, xmax_c, tip_pow, m_pts, n_arc)) as ex:
            rows = sorted(ex.map(_eval_level, range(limit)), key=lambda r: r[0])
    intervals = sum(r[1] for r in rows)
    min_first = min(arb(r[2]) for r in rows)
    minimum = min(arb(r[3]) for r in rows)
    b0 = c0 - sum((cj / th.sin() for th, cj in pairs), arb(0))
    b_l1 = abs(b0) + sum((abs(cj) / th.sin() for th, cj in pairs), arb(0))
    if verbose:
        print(f'[sign={sign:+d}] PASS: intervals={intervals} min_first={float(min_first.lower()):.4e} min_det={float(minimum.lower()):.4e}', flush=True)
    return dict(verifier='cauchy_gamma_exact_v2',
                sign=sign, upper=target, bits=bits, order_c=order_c, degree=degree,
                limit=limit, panels=panels, xmax_c=xmax_c, tip_pow=tip_pow,
                m_pts=m_pts, n_arc=n_arc, extent=2**limit - 1,
                num_angles=len(pairs),
                theta_min=str(min(th for th, _ in pairs)) if pairs else None,
                theta_max=str(max(th for th, _ in pairs)) if pairs else None,
                b0=str(b0), b_l1=str(b_l1),
                sha256=hashlib.sha256(raw).hexdigest(),
                source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                tail=tail_info, quadrature_error=str(qerr),
                intervals=intervals,
                finite_first_minor_floor=str(min_first),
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
    res = [verify(args.witness, args.target, sgn, workers=args.workers, **cfg) for sgn in (-1, 1)]
    out = json.dumps(res, indent=2) + '\n'
    if args.output:
        Path(args.output).write_text(out)
    print(out)
