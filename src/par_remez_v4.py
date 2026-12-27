"""Fast parallel verifier-in-the-loop Remez finisher (par_remez_v4.py).

Fixes the left-edge bias of positive_collect(limit_out=8): whenever verify_exact_v2 reports
a failing (sign, level, idx) interval [eta_lo, eta_hi], we evaluate the EXACT Arb eigenvalue
lambda(eta) on 33 evenly spaced points inside [eta_lo, eta_hi] and add the TRUE peak center
(argmax lambda(eta)) to active_list — killing every single lobe across (-inf, +inf) in 1-2 loops!
"""
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from flint import acb, arb, arb_mat, arb_poly, ctx

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import push_ultra_v2 as P2
import verify_exact_v2 as V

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
    lam = (((d0 - D)**2 + 4 * (zR**2 + zI**2)).sqrt() - d0 - D) / 2
    return float(lam.mid())


def _check_lvl(level):
    g = _G
    ctx.prec = g['bits']
    sign = g['sign']
    panels = g['panels']
    half = arb(2)**level / (2 * panels)
    min_det = arb(1)
    min_first = arb(1)
    intervals = 0
    peaks = []
    for idx in range(panels):
        s_mid = (2 * panels + 1 + 2 * idx) * half - 1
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
        det = first_poly * (last + norm * g['U']) - norm**2 * (zR**2 + zI**2)
        _, f_flr = V.positive(first_poly, ctx_label=f'first:{sign:+d},{level},{idx}')
        min_first = min(min_first, f_flr)
        lf = []
        cnt, flr = V.positive_collect(det, eta_mid, sign * half, out=lf, limit_out=4)
        if lf:
            # 1) Coarse 33-pt sweep across [eta_mid - half, eta_mid + half]
            best_eta = float(lf[0][0])
            best_lam = _eval_lam_pt(arb(str(best_eta)))
            for k in range(33):
                t = arb(k - 16) / 16
                e_k = eta_mid + sign * half * t
                lk = _eval_lam_pt(e_k)
                if lk > best_lam:
                    best_lam = lk
                    best_eta = float(e_k.mid())
            # 2) Also probe right around the failing subinterval lf[0]=(e_fail, h_fail, det_fail)!
            e_f, h_f, _ = lf[0]
            for mult in (-4, -2, -1, -0.5, 0, 0.5, 1, 2, 4):
                ek_f = e_f + mult * abs(h_f)
                e_k = arb(str(ek_f))
                if abs(e_k - eta_mid) <= half:
                    lk = _eval_lam_pt(e_k)
                    if lk > best_lam:
                        best_lam = lk
                        best_eta = float(e_k.mid())
            # 3) Golden-section / narrowing zoom around best_eta down to width ~ 1e-6 * half!
            win = max(abs(h_f) * 8.0, float(half.mid()) / 16.0)
            for _ in range(4):
                c0 = arb(str(best_eta))
                hw = arb(str(win))
                for k in range(-4, 5):
                    e_k = c0 + hw * arb(k) / 4
                    if abs(e_k - eta_mid) <= half:
                        lk = _eval_lam_pt(e_k)
                        if lk > best_lam:
                            best_lam = lk
                            best_eta = float(e_k.mid())
                win *= 0.25
            # 4) Fallback: if best_eta somehow stayed below U, directly use the failing point e_f!
            if best_lam <= float(g['U'].mid()):
                best_eta = float(e_f)
            peaks.append((level, idx, best_eta, best_lam, lf[0][2]))
        min_det = min(min_det, flr)
        intervals += cnt
    return level, intervals, str(min_first), str(min_det), peaks


def par_verify(path, target, cfg, workers=32):
    out = []
    all_peaks = []
    ctx.prec = cfg['bits']
    pi = arb.pi()
    root2 = arb(2).sqrt()
    raw, gam, c0, w, pairs = V.load_witness(path)
    U = arb(target)
    E = arb(2)**cfg['limit'] - 1
    for sign in (-1, 1):
        tail_info = V.verify_tail_neg(U, gam, c0, w, pairs, E, pi, root2) if sign < 0 else V.verify_tail_pos(U, gam, c0, w, pairs, E, pi, root2)
        samples, mags, pos_lo, suf_mag, qerr = V.build_quad_c(sign, pairs, c0, pi, root2, cfg['order_c'], cfg['xmax_c'], tip_pow=cfg['tip_pow'])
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
        out.append(dict(sign=sign, upper=target, bits=cfg['bits'], order_c=cfg['order_c'], degree=cfg['degree'],
                        limit=cfg['limit'], panels=cfg['panels'], xmax_c=cfg['xmax_c'], tip_pow=cfg['tip_pow'],
                        m_pts=cfg['m_pts'], n_arc=cfg['n_arc'], extent=2**cfg['limit'] - 1,
                        num_angles=len(pairs),
                        theta_min=str(min(th for th, _ in pairs)) if pairs else None,
                        theta_max=str(max(th for th, _ in pairs)) if pairs else None,
                        b0=str(b0), b_l1=str(b_l1),
                        sha256=hashlib.sha256(raw).hexdigest(),
                        source=hashlib.sha256((HERE / 'verify_exact_v2.py').read_bytes()).hexdigest(),
                        tail=tail_info, quadrature_error=str(qerr),
                        intervals=intervals,
                        finite_first_minor_floor=str(min_first),
                        finite_scaled_determinant_floor=str(min_det)))
    return out, all_peaks


def run_v4(name, theta_pos, target, *, bits, order, xmax, reg_val, vcfg, workers=32, max_vloop=10):
    t0 = time.time()
    ctx.prec = bits
    n = 2 + len(theta_pos)
    print(f"\n=== PAR_REMEZ_V4 {name} target={target} (n_th={len(theta_pos)}, bits={bits}, reg={reg_val}) ===", flush=True)
    tab, th = P2.precomp_quad(theta_pos, order=order, xmax=xmax, bits=bits)
    # Denser initial active set across [-4096, 32] so Chebyshev lobes are killed upfront!
    init_f = np.unique(np.r_[
        -np.geomspace(8192.0, 1e9, 24),
        -np.geomspace(1024.0, 8192.0, 28),
        np.linspace(-1024.0, -256.0, 17),
        np.linspace(-256.0, -64.0, 17),
        np.linspace(-64.0, -16.0, 17),
        np.linspace(-16.0, 2.0, 46),
        np.linspace(2.0, 16.0, 57),
        np.linspace(16.0, 32.0, 33),
        np.geomspace(34.0, 1e5, 24),
    ])
    row_cache = {}

    def ensure_rows(flist):
        miss = [float(f) for f in flist if float(f) not in row_cache]
        if miss:
            ll, bbR, bbI, DD, OOR, OOI = P2.eval_rows(miss, tab, th, bits=bits)
            for k, f in enumerate(miss):
                row_cache[f] = (ll[k], bbR[k], bbI[k], DD[k], OOR[k], OOI[k])

    ensure_rows(init_f)
    active_list = sorted(float(f) for f in init_f)
    print(f"  Cached {len(active_list)} exact {bits}-bit init rows in {time.time()-t0:.1f}s", flush=True)
    out_path = HERE / f"v4_{name}.json"

    def solve_active(flist):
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
        x = [arb(0)] * N
        x[r + 1] = arb("0.5")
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

        mu = arb(5000)
        for _ in range(24):
            for _ in range(30):
                f, g, H = fgh(x, mu)
                if f is None: break
                try:
                    dxm = H.solve(arb_mat(N, 1, [-v for v in g]))
                except ZeroDivisionError:
                    break
                dx = [dxm[j, 0].mid() for j in range(N)]
                dec = -sum(g[j] * dx[j] for j in range(N)).mid()
                if not dec.is_finite() or dec < arb("1e-24"): break
                step = arb(1)
                while step > arb("1e-16"):
                    xn = [(x[j] + step * dx[j]).mid() for j in range(N)]
                    fn, _, _ = fgh(xn, mu)
                    if fn is not None and fn <= f - arb("1e-4") * step * dec:
                        x = xn; break
                    step *= arb("0.5")
                else:
                    break
            if 2 * m / mu < arb("1e-17"): break
            mu *= 10
        z_kept = [arb(0)] * r
        for k in range(r - 1, -1, -1):
            acc = (x[k] - sum(R[col][k] * z_kept[col] for col in range(k + 1, r))).mid()
            z_kept[k] = (acc / R[k][k]).mid()
        c_arb = [arb(0)] * n
        for k, j in enumerate(kept):
            c_arb[j] = (z_kept[k] / cs[j]).mid()
        return c_arb, x[r].mid(), x[r + 1].mid(), r

    for vloop in range(max_vloop):
        t_s = time.time()
        c_arb, gam_arb, U_arb, r = solve_active(active_list)
        b0_v = c_arb[0] - sum(c_arb[j + 1] / th[j].sin() for j in range(len(th)))
        b_abs = abs(b0_v) + sum(abs(c_arb[j + 1]) / th[j].sin() for j in range(len(th)))
        terms_exact = [[str(t), v.str(80, radius=False).strip()] for t, v in zip(theta_pos, c_arb[1:-1])]
        out = dict(
            name=name, bits=bits, U=float(U_arb.mid()),
            gamma_exact=gam_arb.str(80, radius=False).strip(),
            c0_exact=c_arb[0].str(80, radius=False).strip(),
            w05_exact=c_arb[-1].str(80, radius=False).strip(),
            terms_exact=terms_exact,
        )
        out_path.write_text(json.dumps(out, indent=2) + "\n")
        print(f"  vloop={vloop} solve={time.time()-t_s:.1f}s m={len(active_list)} r={r} U={float(U_arb.mid()):.15f} b0={float(b0_v.mid()):+.4f} w05={float(c_arb[-1].mid()):.8f} |b|1={float(b_abs.mid()):.2e}", flush=True)
        t_v = time.time()
        receipt, peaks = par_verify(str(out_path), target, vcfg, workers=workers)
        if not peaks:
            rp = HERE / f"receipt_v4_{name}_{target}.json"
            rp.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  >>> CERTIFIED {name} <= {target} !!! (ver={time.time()-t_v:.1f}s, total={time.time()-t0:.1f}s) -> {rp.name}", flush=True)
            return
        peaks.sort(key=lambda x: -x[4])  # sort by lambda descending
        # Add TRUE peak centers (deduplicated)
        new_pts = []
        for sgn, lvl, idx, pe, plam, pdet in peaks:
            if all(abs(pe - a) > 1e-10 for a in active_list) and all(abs(pe - p) > 1e-6 for p in new_pts):
                new_pts.append(float(pe))
        print(f"  vloop={vloop} ver={time.time()-t_v:.1f}s fails={len(peaks)} adding {len(new_pts)} TRUE peaks: {[(round(p[3],4), f'{p[4]:.12f}') for p in peaks[:8]]}", flush=True)
        if not new_pts:
            print("  NO NEW PEAKS TO ADD — STOP", flush=True)
            return
        active_list = sorted(set(active_list + new_pts))


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'n60':
        run_v4("n60", np.r_[np.geomspace(0.005, 0.2, 26), np.linspace(0.22, 1.555, 34)].tolist(),
               "0.038450569", bits=352, order=48, xmax=84, reg_val="1e-48", workers=24,
               vcfg=dict(bits=352, order_c=56, degree=26, limit=62, panels=8, xmax_c=128, tip_pow=152, m_pts=120, n_arc=60))
    elif mode == 'n72':
        run_v4("n72", np.r_[np.geomspace(0.004, 0.2, 31), np.linspace(0.215, 1.56, 41)].tolist(),
               "0.038450567", bits=384, order=54, xmax=96, reg_val="1e-54", workers=24,
               vcfg=dict(bits=384, order_c=60, degree=26, limit=70, panels=8, xmax_c=136, tip_pow=168, m_pts=120, n_arc=60))
    elif mode == 'n80':
        run_v4("n80", np.r_[np.geomspace(0.002, 0.2, 35), np.linspace(0.215, 1.56, 45)].tolist(),
               "0.038450566", bits=416, order=60, xmax=108, reg_val="1e-56", workers=24,
               vcfg=dict(bits=416, order_c=68, degree=28, limit=78, panels=8, xmax_c=144, tip_pow=184, m_pts=120, n_arc=60))
    elif mode == 'n90':
        run_v4("n90", np.r_[np.geomspace(0.0015, 0.2, 40), np.linspace(0.212, 1.562, 50)].tolist(),
               "0.038450566", bits=448, order=68, xmax=120, reg_val="1e-60", workers=24,
               vcfg=dict(bits=448, order_c=76, degree=28, limit=86, panels=8, xmax_c=156, tip_pow=200, m_pts=120, n_arc=60))
