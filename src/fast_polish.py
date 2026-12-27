"""Fast warm-started parallel exact-Arb Remez polisher + verifier (fast_polish.py).

Takes a warm witness JSON (e.g. v6_n72g.json, v6_n80g.json, v6_n90g.json) and:
  1. Checks exact Arb lambda(eta) across a dense global grid + local windows around active peaks.
  2. When a narrow quadratic peak (caused by D(eta) curvature between two active points a < pe < b)
     violates target, adds the golden-section-refined peak AND a 3-point inner bracket
     (shrinking interval width by ~4x and peak excess by ~16x per solve!).
  3. Warm-starts the 384-448 bit Arb barrier solver from the previous (c, gamma, U) with
     auto-selected mu_init and aggressive mu*=25 continuation, cutting solve time ~10x!
  4. Once the dense grid + zooms pass target - slack, runs parallel verify_exact_final.py.
     Any failing subinterval feeds its zoomed true peak back into the warm-start loop.
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from flint import acb, arb, arb_mat, arb_poly, ctx

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import push_ultra_v2 as P2
import verify_exact_final as V

_G = {}


def _init_par(path, target, sign, bits, order_c, degree, panels, xmax_c, tip_pow, m_pts, n_arc):
    ctx.prec = bits
    pi = arb.pi()
    im = acb(0, 1)
    root2 = arb(2).sqrt()
    raw, gam, c0, w, pairs = V.load_witness(path)
    U = arb(target)
    samples, mags, pos_lo, suf_mag, qerr = V.build_quad_c(sign, pairs, c0, pi, root2, order_c, xmax_c, tip_pow=tip_pow)
    _G.update(dict(
        sign=sign, bits=bits, degree=degree, panels=panels, xmax_c=xmax_c,
        m_pts=m_pts, n_arc=n_arc, pi=pi, im=im, root2=root2, one=arb_poly([1]),
        gam=gam, c0=c0, w=w, pairs=pairs, U=U,
        samples=samples, mags=mags, pos_lo=pos_lo, suf_mag=suf_mag, qerr=qerr,
    ))


def _eval_lam_pt(eta_arb):
    g = _G
    sgn = -1 if eta_arb < 0 else 1
    s = abs(eta_arb)
    zR_c, zI_c = V.offdiag_c(g['samples'], g['mags'], g['pos_lo'], g['suf_mag'], g['qerr'],
                             sgn, s, arb(0), g['gam'], 1, g['root2'], g['xmax_c'])
    zh = (acb(1, -1) / 4) * ((1 - g['im'] * eta_arb) / 4).gamma() / ((3 - g['im'] * eta_arb) / 4).gamma()
    zR = zR_c(arb(0)) + zh.real * g['w']
    zI = zI_c(arb(0)) + zh.imag * g['w']
    d0 = 1 / (1 + (-g['pi'] * eta_arb).exp())
    D = g['c0'] * d0 + 2 * zh.real * g['w'] - sum(
        (cj * (eta_arb * th).exp() / (2 * (g['pi'] * eta_arb / 2).cosh()) for th, cj in g['pairs']), arb(0)
    )
    lam = (((d0 - D) ** 2 + 4 * (zR ** 2 + zI ** 2)).sqrt() - d0 - D) / 2
    return float(lam.mid())


def _positive_collect_split(poly, eta_mid, half, out, limit_out=4, depth=0, max_depth=28, u_mid=arb(0), u_half=arb(1)):
    """Lightweight Arb bisection returning first few failing subintervals (eta, half, det)."""
    val = poly(u_mid + arb(0, u_half.upper()))
    if val > 0:
        return 1, val.lower()
    c_mid = poly(u_mid)
    if depth >= max_depth or (depth >= 14 and c_mid < 0):
        if len(out) < limit_out:
            out.append((float((eta_mid + u_mid * half).mid()), float((u_half * half).mid()), float(c_mid.mid())))
        return 1, c_mid.lower()
    h2 = u_half / 2
    c1, f1 = _positive_collect_split(poly, eta_mid, half, out, limit_out, depth + 1, max_depth, u_mid - h2, h2)
    c2, f2 = _positive_collect_split(poly, eta_mid, half, out, limit_out, depth + 1, max_depth, u_mid + h2, h2)
    return c1 + c2, min(f1, f2)


def _check_subinterval(s_mid, half, sign, split_depth=0):
    g = _G
    eta_mid = sign * s_mid
    zR_c, zI_c = V.offdiag_c(g['samples'], g['mags'], g['pos_lo'], g['suf_mag'], g['qerr'],
                             sign, s_mid, half, g['gam'], g['degree'], g['root2'], g['xmax_c'])
    zR_h, zI_h = V.h_poly_cauchy(eta_mid, sign * half, g['degree'], g['pi'], g['im'],
                                 m_pts=g['m_pts'], n_arc=g['n_arc'])
    zR = zR_c + zR_h * g['w']
    zI = zI_c + zI_h * g['w']
    decay = V.exponential(g['pi'], s_mid, half, g['degree'])
    norm = g['one'] + decay
    first = g['one'] if sign > 0 else decay
    first_poly = first + norm * g['U']
    last = first * g['c0'] + norm * (zR_h * (2 * g['w']))
    for th, cj in g['pairs']:
        last -= V.exponential(g['pi'] / 2 - sign * th, s_mid, half, g['degree']) * cj
    det = first_poly * (last + norm * g['U']) - norm ** 2 * (zR ** 2 + zI ** 2)
    _, f_flr = V.positive(first_poly, ctx_label=f'first:{sign:+d},{float(s_mid.mid()):.4g}')
    # Try fast exact certification via verify_exact_final.positive first!
    try:
        cnt, flr = V.positive(det, ctx_label=f'det:{sign:+d},{float(s_mid.mid()):.4g}')
        return cnt, f_flr, flr, []
    except ArithmeticError:
        pass
    # If negative center or unresolved radius: check center directly for adaptive splitting
    lf = []
    _positive_collect_split(det, eta_mid, sign * half, lf, limit_out=4)
    if lf and lf[0][2] < 0:
        # True violation found — zoom around failing subinterval
        e_f, h_f, _ = lf[0]
        best_eta = e_f
        best_lam = _eval_lam_pt(arb(str(best_eta)))
        for k in range(33):
            e_k = eta_mid + sign * half * (arb(k - 16) / 16)
            lk = _eval_lam_pt(e_k)
            if lk > best_lam:
                best_lam = lk
                best_eta = float(e_k.mid())
        for mult in (-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4):
            e_k = arb(str(e_f + mult * abs(h_f)))
            if abs(e_k - eta_mid) <= half:
                lk = _eval_lam_pt(e_k)
                if lk > best_lam:
                    best_lam = lk
                    best_eta = float(e_k.mid())
        win = max(abs(h_f) * 8.0, float(half.mid()) / 16.0)
        for _ in range(6):
            c0 = arb(str(best_eta))
            hw = arb(str(win))
            for k in range(-4, 5):
                e_k = c0 + hw * (arb(k) / 4)
                if abs(e_k - eta_mid) <= half:
                    lk = _eval_lam_pt(e_k)
                    if lk > best_lam:
                        best_lam = lk
                        best_eta = float(e_k.mid())
            win *= 0.25
        if best_lam <= float(g['U'].mid()):
            best_eta = e_f
        return 0, f_flr, arb(-1), [(best_eta, best_lam, lf[0][2])]
    # Radius too wide around positive center -> adaptive exact split matching verify_exact_final!
    if split_depth < 6:
        hh = half / 2
        c1, ff1, d1, p1 = _check_subinterval(s_mid - hh, hh, sign, split_depth + 1)
        c2, ff2, d2, p2 = _check_subinterval(s_mid + hh, hh, sign, split_depth + 1)
        return c1 + c2, min(ff1, ff2), min(d1, d2), p1 + p2
    return 0, f_flr, arb(-1), [(float(eta_mid.mid()), _eval_lam_pt(eta_mid), 0.0)]


def _check_lvl(level):
    g = _G
    ctx.prec = g['bits']
    sign = g['sign']
    panels = g['panels']
    half = arb(2) ** level / (2 * panels)
    min_det = arb(1)
    min_first = arb(1)
    intervals = 0
    peaks = []
    for idx in range(panels):
        s_mid = (2 * panels + 1 + 2 * idx) * half - 1
        cnt, f_flr, d_flr, pks = _check_subinterval(s_mid, half, sign, 0)
        intervals += cnt
        min_first = min(min_first, f_flr)
        min_det = min(min_det, d_flr)
        for pe, plam, pdet in pks:
            peaks.append((level, idx, pe, plam, pdet))
    return level, intervals, str(min_first), str(min_det), peaks


def par_verify_final(path, target, cfg, workers=32):
    out = []
    all_peaks = []
    ctx.prec = cfg['bits']
    pi = arb.pi()
    root2 = arb(2).sqrt()
    raw, gam, c0, w, pairs = V.load_witness(path)
    U = arb(target)
    E = arb(2) ** cfg['limit'] - 1
    for sign in (-1, 1):
        tail_info = V.verify_tail_neg(U, gam, c0, w, pairs, E, pi, root2) if sign < 0 else V.verify_tail_pos(U, gam, c0, w, pairs, E, pi, root2)
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_par,
                                 initargs=(path, target, sign, cfg['bits'], cfg['order_c'], cfg['degree'],
                                           cfg['panels'], cfg['xmax_c'], cfg['tip_pow'], cfg['m_pts'], cfg['n_arc'])) as ex:
            rows = sorted(ex.map(_check_lvl, range(cfg['limit'])), key=lambda r: r[0])
        intervals = sum(r[1] for r in rows)
        min_first = min(arb(r[2]) for r in rows)
        min_det = min(arb(r[3]) for r in rows)
        pks = [p for r in rows for p in r[4]]
        all_peaks.extend((sign, *p) for p in pks)
        b0 = c0 - sum((cj / th.sin() for th, cj in pairs), arb(0))
        b_l1 = abs(b0) + sum((abs(cj) / th.sin() for th, cj in pairs), arb(0))
        samples, _, _, _, qerr = V.build_quad_c(sign, pairs, c0, pi, root2, cfg['order_c'], cfg['xmax_c'], tip_pow=cfg['tip_pow'])
        out.append(dict(verifier='cauchy_gamma_exact_v2',
                        sign=sign, upper=target, bits=cfg['bits'], order_c=cfg['order_c'], degree=cfg['degree'],
                        limit=cfg['limit'], panels=cfg['panels'], xmax_c=cfg['xmax_c'], tip_pow=cfg['tip_pow'],
                        m_pts=cfg['m_pts'], n_arc=cfg['n_arc'], extent=2 ** cfg['limit'] - 1,
                        num_angles=len(pairs),
                        theta_min=str(min(th for th, _ in pairs)) if pairs else None,
                        theta_max=str(max(th for th, _ in pairs)) if pairs else None,
                        b0=str(b0), b_l1=str(b_l1),
                        sha256=hashlib.sha256(raw).hexdigest(),
                        source=hashlib.sha256(Path(V.__file__).read_bytes()).hexdigest(),
                        tail=tail_info, quadrature_error=str(qerr),
                        intervals=intervals,
                        finite_first_minor_floor=str(min_first),
                        finite_scaled_determinant_floor=str(min_det)))
    return out, all_peaks


def eval_single_lam(ef, tab, th, c_arb, gam_arb, bits):
    ctx.prec = bits
    ll, bbR, bbI, DD, OOR, OOI = P2.eval_rows([float(ef)], tab, th, bits=bits)
    l0, bR, bI, Dr, ORr, OIr = ll[0], bbR[0], bbI[0], DD[0], OOR[0], OOI[0]
    n = len(c_arb)
    dv = sum(Dr[j] * c_arb[j] for j in range(n))
    zr = bR + gam_arb + sum(ORr[j] * c_arb[j] for j in range(n))
    zi = bI + sum(OIr[j] * c_arb[j] for j in range(n))
    return (((l0 - dv) ** 2 + 4 * (zr * zr + zi * zi)).sqrt() - l0 - dv) / 2


def run_polish(name, seed_path, target, *, bits, order, xmax, reg_val, vcfg, workers=32, max_inner=20, max_vloop=12):
    t0 = time.time()
    ctx.prec = bits
    seed = json.loads(Path(seed_path).read_text())
    theta_pos = [float(t) for t, _ in seed['terms_exact']]
    c_arb = [arb(seed['c0_exact'])] + [arb(v) for _, v in seed['terms_exact']] + [arb(seed['w05_exact'])]
    gam_arb = arb(seed['gamma_exact'])
    U_arb = arb(str(seed['U']))
    n = 2 + len(theta_pos)
    print(f"\n=== FAST_POLISH {name} from {Path(seed_path).name} -> target={target} (n_th={len(theta_pos)}, bits={bits}, U0={float(U_arb.mid()):.12f}) ===", flush=True)
    tab, th = P2.precomp_quad(theta_pos, order=order, xmax=xmax, bits=bits)
    # Base grids identical to par_remez_v6 so initial active points match closely!
    init_f = np.unique(np.r_[
        -np.geomspace(256.0, 1e9, 45),
        np.linspace(-256.0, -64.0, 25),
        np.linspace(-64.0, -16.0, 33),
        np.linspace(-16.0, 4.0, 61),
        np.linspace(4.0, 16.0, 25),
        np.geomspace(16.5, 1e5, 36),
    ])
    scan_f = np.unique(np.r_[
        init_f,
        -np.geomspace(1024.0, 1e10, 120),
        np.linspace(-1024.0, -256.0, 65),
        np.linspace(-256.0, -64.0, 97),
        np.linspace(-64.0, -16.0, 97),
        np.linspace(-16.0, 4.0, 161),
        np.linspace(4.0, 25.0, 211),
        np.geomspace(25.2, 1e6, 80),
    ])
    row_cache = {}

    def ensure_rows(flist):
        miss = [float(f) for f in flist if float(f) not in row_cache]
        if miss:
            ll, bbR, bbI, DD, OOR, OOI = P2.eval_rows(miss, tab, th, bits=bits)
            for k, f in enumerate(miss):
                row_cache[f] = (ll[k], bbR[k], bbI[k], DD[k], OOR[k], OOI[k])

    ensure_rows(scan_f)
    active_list = sorted(float(f) for f in init_f)
    scan_list = sorted(float(f) for f in scan_f)
    out_path = HERE / f"fp_{name}.json"
    print(f"  Cached {len(scan_list)} rows in {time.time()-t0:.1f}s", flush=True)

    def save_sol(c_v, gam_v, U_v):
        terms_exact = [[t_str, v.str(80, radius=False).strip()] for (t_str, _), v in zip(seed['terms_exact'], c_v[1:-1])]
        out = dict(
            name=name, bits=bits, U=float(U_v.mid()),
            gamma_exact=gam_v.str(80, radius=False).strip(),
            c0_exact=c_v[0].str(80, radius=False).strip(),
            w05_exact=c_v[-1].str(80, radius=False).strip(),
            terms_exact=terms_exact,
        )
        out_path.write_text(json.dumps(out, indent=2) + "\n")

    def eval_rows_lam(flist, c_v, gam_v):
        ensure_rows(flist)
        vals = []
        for f in flist:
            l0, bR, bI, Dr, ORr, OIr = row_cache[float(f)]
            dv = sum(Dr[j] * c_v[j] for j in range(n))
            zr = bR + gam_v + sum(ORr[j] * c_v[j] for j in range(n))
            zi = bI + sum(OIr[j] * c_v[j] for j in range(n))
            v = (((l0 - dv) ** 2 + 4 * (zr * zr + zi * zi)).sqrt() - l0 - dv) / 2
            vals.append(v.mid())
        return vals

    def solve_active(flist, c_warm=None, gam_warm=None, U_warm=None):
        ctx.prec = bits
        ensure_rows(flist)
        ll = [row_cache[f][0] for f in flist] + [arb(0), arb(1)]
        bbR = [row_cache[f][1] for f in flist] + [arb(0), arb(0)]
        bbI = [row_cache[f][2] for f in flist] + [arb(0), arb(0)]
        DD = [row_cache[f][3] for f in flist] + [[arb(0)] * n, [arb(1)] + [arb(0)] * (n - 1)]
        OOR = [row_cache[f][4] for f in flist] + [[arb(0)] * n, [arb(0)] * n]
        OOI = [row_cache[f][5] for f in flist] + [[arb(0)] * n, [arb(0)] * n]
        m = len(ll)
        cs = [max(max(abs(DD[i][j]), abs(OOR[i][j]), abs(OOI[i][j])) for i in range(m)) for j in range(n)]
        cs = [v if v > 0 else arb(1) for v in cs]
        Q, R, kept = [], [], []
        for j in range(n):
            v = [DD[i][j].mid() / cs[j].mid() for i in range(m)] + \
                [OOR[i][j].mid() / cs[j].mid() for i in range(m)] + \
                [OOI[i][j].mid() / cs[j].mid() for i in range(m)]
            proj = []
            for q in Q:
                dot = sum(a * b for a, b in zip(v, q)).mid()
                proj.append(dot)
                v = [(a - dot * b).mid() for a, b in zip(v, q)]
            for iq, q in enumerate(Q):
                dot = sum(a * b for a, b in zip(v, q)).mid()
                proj[iq] = (proj[iq] + dot).mid()
                v = [(a - dot * b).mid() for a, b in zip(v, q)]
            nrm = sum(a * a for a in v).sqrt().mid()
            if nrm > arb("1e-80"):
                Q.append([(a / nrm).mid() for a in v])
                proj.append(nrm)
                R.append(proj)
                kept.append(j)
        r = len(Q)
        Dm = arb_mat(m, r, [Q[k][i] for i in range(m) for k in range(r)])
        ORm = arb_mat(m, r, [Q[k][m + i] for i in range(m) for k in range(r)])
        OIm = arb_mat(m, r, [Q[k][2 * m + i] for i in range(m) for k in range(r)])
        N = r + 2
        reg = arb(reg_val)

        def fgh(xv, mu):
            ym = arb_mat(r, 1, xv[:r])
            gam = xv[r]; U = xv[r + 1]
            Dy = Dm * ym; ORy = ORm * ym; OIy = OIm * ym
            a = [ll[i] + U for i in range(m)]
            d = [Dy[i, 0] + U for i in range(m)]
            zR = [bbR[i] + ORy[i, 0] + gam for i in range(m)]
            zI = [bbI[i] + OIy[i, 0] for i in range(m)]
            s = [a[i] * d[i] - zR[i] * zR[i] - zI[i] * zI[i] for i in range(m)]
            if any(not (ai > 0 and di > 0 and si > 0) for ai, di, si in zip(a, d, s)):
                return None, None, None
            f = mu * U - sum(si.log() for si in s) + arb("0.5") * reg * mu * sum(v * v for v in xv[:r])
            inv_s = [arb(1) / si for si in s]
            J_data = []
            for i in range(m):
                si_i = inv_s[i]; ai = a[i]; zri = zR[i]; zii = zI[i]
                for j in range(r):
                    J_data.append((ai * Dm[i, j] - 2 * zri * ORm[i, j] - 2 * zii * OIm[i, j]) * si_i)
                J_data.append(-2 * zri * si_i)
                J_data.append((ai + d[i]) * si_i)
            J = arb_mat(m, N, J_data)
            ones = arb_mat(m, 1, [arb(1)] * m)
            gmat = -(J.transpose() * ones)
            g = [gmat[j, 0] for j in range(N)]
            for j in range(r):
                g[j] += reg * mu * xv[j]
            g[r + 1] += mu
            H = J.transpose() * J
            sq = [(2 * v).sqrt() for v in inv_s]
            SR = arb_mat(m, r, [ORm[i, j] * sq[i] for i in range(m) for j in range(r)])
            SI = arb_mat(m, r, [OIm[i, j] * sq[i] for i in range(m) for j in range(r)])
            Hsub = SR.transpose() * SR + SI.transpose() * SI
            invs_m = arb_mat(1, m, inv_s)
            hu_m = -(invs_m * Dm)
            hr_m = arb(2) * (invs_m * ORm)
            for j in range(r):
                H[j, j] += reg * mu
                for k in range(r):
                    H[j, k] += Hsub[j, k]
                H[j, r] += hr_m[0, j]; H[r, j] += hr_m[0, j]
                H[j, r + 1] += hu_m[0, j]; H[r + 1, j] += hu_m[0, j]
            ssw = sum(2 * v for v in inv_s)
            H[r, r] += ssw
            H[r + 1, r + 1] -= ssw
            return f, g, H

        # Build warm-start x if provided and feasible!
        warm_ok = False
        if c_warm is not None and len(kept) == r:
            z_k = [(cs[j] * c_warm[j]).mid() for j in kept]
            y_w = [arb(0)] * r
            for k in range(r):
                y_w[k] = sum(R[col][k] * z_k[col] for col in range(k, r)).mid()
            # Compute max violation on flist to bump U_start cleanly
            max_l = max(eval_rows_lam(flist, c_warm, gam_warm))
            # Check extra two rows (0, 1): gam>=? and c0+U>0
            bump = max(arb(0), max_l - U_warm)
            U_start = (max(U_warm, max_l) + max(arb("1e-11"), bump * arb("0.15"))).mid()
            x_w = y_w + [gam_warm.mid(), U_start]
            if fgh(x_w, arb(1e6))[0] is not None:
                x = x_w
                # Choose mu_init matched to the current barrier scale!
                gap_est = float(max(arb("1e-12"), U_start - U_warm).mid())
                mu = arb(str(min(1e9, max(5000.0, m / gap_est))))
                warm_ok = True
        if not warm_ok:
            x = [arb(0)] * N
            x[r + 1] = arb("0.5")
            mu = arb(5000)

        for _ in range(14 if warm_ok else 24):
            for _ in range(25):
                f, g, H = fgh(x, mu)
                if f is None:
                    break
                try:
                    dxm = H.solve(arb_mat(N, 1, [-v for v in g]))
                except ZeroDivisionError:
                    break
                dx = [dxm[j, 0].mid() for j in range(N)]
                dec = -sum(g[j] * dx[j] for j in range(N)).mid()
                if not dec.is_finite() or dec < arb("1e-22"):
                    break
                step = arb(1)
                while step > arb("1e-16"):
                    xn = [(x[j] + step * dx[j]).mid() for j in range(N)]
                    fn, _, _ = fgh(xn, mu)
                    if fn is not None and fn <= f - arb("1e-4") * step * dec:
                        x = xn
                        break
                    step *= arb("0.5")
                else:
                    break
            if 2 * m / mu < arb("1e-17"):
                break
            mu *= 25 if warm_ok else 10
        z_kept = [arb(0)] * r
        for k in range(r - 1, -1, -1):
            acc = (x[k] - sum(R[col][k] * z_kept[col] for col in range(k + 1, r))).mid()
            z_kept[k] = (acc / R[k][k]).mid()
        c_out = [arb(0)] * n
        for k, j in enumerate(kept):
            c_out[j] = (z_kept[k] / cs[j]).mid()
        return c_out, x[r].mid(), x[r + 1].mid(), r, float((2 * m / mu).mid()), warm_ok

    def bracket_add(pe, a_list, existing_new):
        """Given peak pe, add pe plus inner 1/4-width bracket points between nearest active neighbors."""
        pts = [pe]
        lefts = [a for a in a_list if a < pe - 1e-11]
        rights = [a for a in a_list if a > pe + 1e-11]
        dL = (pe - max(lefts)) if lefts else 0.0
        dR = (min(rights) - pe) if rights else 0.0
        if 0 < dL < 0.15:
            pts.append(pe - 0.5 * dL)
        if 0 < dR < 0.15:
            pts.append(pe + 0.5 * dR)
        added = []
        for p in pts:
            if all(abs(p - a) > 1e-11 for a in a_list) and all(abs(p - q) > 1e-11 for q in existing_new) and all(abs(p - q) > 1e-11 for q in added):
                added.append(float(p))
        return added

    def refine_peak(pe, win, c_v, gam_v):
        best_e = float(pe)
        best_l = float(eval_single_lam(best_e, tab, th, c_v, gam_v, bits).mid())
        w = float(win)
        for _ in range(5):
            cands = [best_e + w * k / 4.0 for k in range(-4, 5)]
            vals = eval_rows_lam(cands, c_v, gam_v)
            for ce, cv in zip(cands, vals):
                fv = float(cv.mid())
                if fv > best_l:
                    best_l = fv
                    best_e = float(ce)
            w *= 0.25
        return best_e, best_l

    def inner_polish(c_v, gam_v, U_v, extra_seeds, n_iters):
        nonlocal active_list
        for pe in extra_seeds:
            if all(abs(pe - a) > 1e-11 for a in active_list):
                active_list.append(float(pe))
        active_list = sorted(set(active_list))
        for it in range(n_iters):
            vals = eval_rows_lam(scan_list, c_v, gam_v)
            peaks = []
            for i in range(1, len(scan_list) - 1):
                if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > U_v + arb("1e-12"):
                    pe, pl = refine_peak(scan_list[i], 0.5 * (scan_list[i + 1] - scan_list[i - 1]), c_v, gam_v)
                    peaks.append((pl, pe))
            # Also probe around recently added tight active clusters (< 0.15 spacing)!
            for i in range(len(active_list) - 1):
                a, b = active_list[i], active_list[i + 1]
                if 1e-9 < b - a < 0.15 and a > -10 and b < 40:
                    mid = 0.5 * (a + b)
                    lm = float(eval_rows_lam([mid], c_v, gam_v)[0].mid())
                    if lm > float(U_v.mid()) + 1e-12:
                        pe, pl = refine_peak(mid, 0.5 * (b - a), c_v, gam_v)
                        peaks.append((pl, pe))
            peaks.sort(key=lambda x: -x[0])
            new_pts = []
            for pl, pe in peaks[:12]:
                new_pts.extend(bracket_add(pe, active_list, new_pts))
            if not new_pts:
                print(f"  [IN] it={it} converged! max_scan={float(max(vals).mid()):.15f} U={float(U_v.mid()):.15f}", flush=True)
                break
            active_list = sorted(set(active_list + new_pts))
            ts = time.time()
            c_v, gam_v, U_v, r, gap, wok = solve_active(active_list, c_v, gam_v, U_v)
            save_sol(c_v, gam_v, U_v)
            b0_v = c_v[0] - sum(c_v[j + 1] / th[j].sin() for j in range(len(th)))
            b_abs = abs(b0_v) + sum(abs(c_v[j + 1]) / th[j].sin() for j in range(len(th)))
            print(f"  [IN] it={it} add={len(new_pts)} top={[(round(p[1],5), f'{p[0]:.12f}') for p in peaks[:4]]} solve={time.time()-ts:.1f}s({'W' if wok else 'C'}) m={len(active_list)} U={float(U_v.mid()):.15f} |b|1={float(b_abs.mid()):.2e}", flush=True)
        return c_v, gam_v, U_v

    # Initial fast inner polish from warm seed!
    c_arb, gam_arb, U_arb = inner_polish(c_arb, gam_arb, U_arb, [], max_inner)
    save_sol(c_arb, gam_arb, U_arb)

    # Outer exact verify_exact_final loop!
    for vloop in range(max_vloop):
        tv = time.time()
        try:
            receipt, peaks = par_verify_final(str(out_path), target, vcfg, workers=workers)
        except ArithmeticError as e:
            print(f"  [VER] vloop={vloop} TAIL ERROR: {e}", flush=True)
            if "pos tail" in str(e) and vcfg['limit'] < 106:
                vcfg['limit'] += 4
                continue
            return False
        if not peaks:
            rp = HERE / f"receipt_fp_{name}_{target}.json"
            rp.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  >>> CERTIFIED {name} <= {target} !!! (ver={time.time()-tv:.1f}s, total={time.time()-t0:.1f}s) -> {rp.name}", flush=True)
            return True
        peaks.sort(key=lambda x: -x[4])
        print(f"  [VER] vloop={vloop} ver={time.time()-tv:.1f}s fails={len(peaks)} top={[(round(p[3],5), f'{p[4]:.12f}') for p in peaks[:6]]}", flush=True)
        new_seeds = []
        for sgn, lvl, idx, pe, plam, pdet in peaks[:12]:
            new_seeds.extend(bracket_add(float(pe), active_list, new_seeds))
        if not new_seeds:
            new_seeds = [float(p[3]) for p in peaks[:4] if all(abs(float(p[3]) - a) > 1e-12 for a in active_list)]
        if not new_seeds:
            print("  NO NEW SEEDS — STOP", flush=True)
            return False
        active_list = sorted(set(active_list + new_seeds))
        ts = time.time()
        c_arb, gam_arb, U_arb, r, gap, wok = solve_active(active_list, c_arb, gam_arb, U_arb)
        save_sol(c_arb, gam_arb, U_arb)
        print(f"  [VER] re-solve={time.time()-ts:.1f}s({'W' if wok else 'C'}) m={len(active_list)} U={float(U_arb.mid()):.15f}", flush=True)
        c_arb, gam_arb, U_arb = inner_polish(c_arb, gam_arb, U_arb, [], 6)
    return False


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['n60', 'n72', 'n80', 'n90'])
    ap.add_argument('--workers', type=int, default=32)
    args = ap.parse_args()
    if args.mode == 'n60':
        run_polish('n60', HERE / 'v6_n60d.json', '0.038450569', bits=352, order=48, xmax=84, reg_val='1e-48', workers=args.workers,
                   vcfg=dict(bits=352, order_c=56, degree=28, limit=62, panels=10, xmax_c=128, tip_pow=152, m_pts=120, n_arc=60))
    elif args.mode == 'n72':
        run_polish('n72', HERE / 'seed_n72.json', '0.038450567', bits=384, order=54, xmax=96, reg_val='1e-54', workers=args.workers,
                   vcfg=dict(bits=384, order_c=60, degree=28, limit=70, panels=10, xmax_c=136, tip_pow=168, m_pts=120, n_arc=60))
    elif args.mode == 'n80':
        run_polish('n80', HERE / 'seed_n80.json', '0.038450566', bits=416, order=60, xmax=108, reg_val='1e-56', workers=args.workers,
                   vcfg=dict(bits=416, order_c=68, degree=28, limit=78, panels=10, xmax_c=144, tip_pow=184, m_pts=120, n_arc=60))
    elif args.mode == 'n90':
        run_polish('n90', HERE / 'seed_n90.json', '0.038450566', bits=448, order=68, xmax=120, reg_val='1e-60', workers=args.workers,
                   vcfg=dict(bits=448, order_c=76, degree=28, limit=86, panels=10, xmax_c=156, tip_pow=200, m_pts=120, n_arc=60))
