"""Robust-SIP margin finisher (robust_sip_567.py) — kills narrow D'' cusps in ONE well-conditioned solve!

Instead of packing 21 points inside 1e-4 width (which ill-conditions the Hessian H),
we enforce a small explicit margin delta_i > 0 on a well-spaced grid (step >= 0.001):
    M(eta_i) + (U - delta_i) I >= 0
so that 0.5 * D'' * (step/2)^2 < delta_i guarantees M(eta) + U I > 0 EVERYWHERE between grid points
in a single well-conditioned solve!
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from flint import arb, arb_mat, ctx

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import push_ultra_v2 as P2
import fast_polish as FP
import cluster_polish_v2 as CP2


def main():
    t0 = time.time()
    bits = 384
    order = 54
    xmax = 96
    reg_val = '1e-54'
    target = sys.argv[1] if len(sys.argv) > 1 else '0.038450567'
    workers = 60
    seed_path = HERE / 'v6_n72g.json'
    vcfg = dict(bits=416, order_c=64, degree=30, limit=70, panels=20, xmax_c=144, tip_pow=176, m_pts=128, n_arc=64)

    ctx.prec = bits
    seed = json.loads(seed_path.read_text())
    theta_pos = [float(t) for t, _ in seed['terms_exact']]
    t_strs = [t for t, _ in seed['terms_exact']]
    c_seed = [arb(seed['c0_exact'])] + [arb(v) for _, v in seed['terms_exact']] + [arb(seed['w05_exact'])]
    gam_seed = arb(seed['gamma_exact'])
    U_seed = arb(str(seed['U']))
    U_target = arb(target)
    n = 2 + len(theta_pos)
    print(f"=== ROBUST_SIP_567 from {seed_path.name} -> target={target} (n_th={len(theta_pos)}, bits={bits}) ===", flush=True)

    tab, th = P2.precomp_quad(theta_pos, order=order, xmax=xmax, bits=bits)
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
        -np.geomspace(1024.0, 1e10, 100),
        np.linspace(-1024.0, -256.0, 65),
        np.linspace(-256.0, -64.0, 97),
        np.linspace(-64.0, -16.0, 97),
        np.linspace(-16.0, 4.0, 161),
        np.linspace(4.0, 20.0, 65),
        np.geomspace(20.5, 1e6, 60),
    ])
    scan_list = sorted(float(f) for f in scan_f)
    row_cache = CP2.par_eval_rows(scan_list, theta_pos, bits, order, xmax, workers=min(workers, 64))
    print(f"  Cached {len(row_cache)} rows in {time.time()-t0:.1f}s", flush=True)

    def ensure_rows(flist):
        miss = [float(f) for f in flist if float(f) not in row_cache]
        if miss:
            if len(miss) >= 12:
                row_cache.update(CP2.par_eval_rows(miss, theta_pos, bits, order, xmax, workers=min(workers, len(miss))))
            else:
                ll, bbR, bbI, DD, OOR, OOI = P2.eval_rows(miss, tab, th, bits=bits)
                for k, f in enumerate(miss):
                    row_cache[f] = (ll[k], bbR[k], bbI[k], DD[k], OOR[k], OOI[k])

    def eval_rows_lam(flist, c_v, gam_v):
        vals = []
        for f in flist:
            l0, bR, bI, Dr, ORr, OIr = row_cache[f]
            dv = sum(Dr[j] * c_v[j] for j in range(n))
            zr = bR + gam_v + sum(ORr[j] * c_v[j] for j in range(n))
            zi = bI + sum(OIr[j] * c_v[j] for j in range(n))
            vals.append(((((l0 - dv) ** 2 + 4 * (zr * zr + zi * zi)).sqrt() - l0 - dv) / 2).mid())
        return vals

    # Base active set (init_f + active scan_f at 1e-9 + negative hotspot points)
    active_set = set(float(f) for f in init_f)
    seed_vals = eval_rows_lam(scan_list, c_seed, gam_seed)
    for f, lv in zip(scan_list, seed_vals):
        if lv > U_seed - arb("1e-9") and all(abs(f - a) > 1e-6 for a in active_set):
            active_set.add(f)

    # Robust margin map: (lo, hi, npts, delta) — step >= 0.001 (100x wider than clusters!), zero ill-conditioning!
    delta_map = {}
    margin_specs = [
        (15.272, 15.288, 17, "5e-5"),   # step=0.001, D''~186 -> bulge<=2.3e-5 < 5e-5!
        (10.570, 10.588, 19, "1e-5"),   # step=0.001, D''~20  -> bulge<=2.5e-6 < 1e-5!
        (7.120,  7.140,  11, "5e-6"),   # step=0.002, D''~5   -> bulge<=2.5e-6 < 5e-6!
        (4.410,  4.440,  9,  "5e-6"),   # step=0.00375, D''~2 -> bulge<=3.5e-6 < 5e-6!
    ]
    for lo, hi, npts, dstr in margin_specs:
        d_val = arb(dstr)
        for p in np.linspace(lo, hi, npts):
            pf = float(p)
            active_set.add(pf)
            delta_map[pf] = max(delta_map.get(pf, arb(0)), d_val)
    # Remove any non-margin active point that sits within 0.0004 of a margin point (keep grid super clean!)
    margin_pts = sorted(delta_map.keys())
    clean_active = []
    for f in sorted(active_set):
        if f in delta_map or all(abs(f - mp) > 4e-4 for mp in margin_pts):
            clean_active.append(f)
    active_list = clean_active
    print(f"  Active set={len(active_list)} (margin_pts={len(margin_pts)}, min step=0.001!)", flush=True)

    def solve_active(flist, dscale="1"):
        ctx.prec = bits
        ds = arb(dscale)
        ensure_rows(flist)
        ll = [row_cache[f][0] for f in flist] + [arb(0), arb(1)]
        bbR = [row_cache[f][1] for f in flist] + [arb(0), arb(0)]
        bbI = [row_cache[f][2] for f in flist] + [arb(0), arb(0)]
        DD = [row_cache[f][3] for f in flist] + [[arb(0)] * n, [arb(1)] + [arb(0)] * (n - 1)]
        OOR = [row_cache[f][4] for f in flist] + [[arb(0)] * n, [arb(0)] * n]
        OOI = [row_cache[f][5] for f in flist] + [[arb(0)] * n, [arb(0)] * n]
        deltas = [delta_map.get(f, arb(0)) * ds for f in flist] + [arb(0), arb(0)]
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
            a = [ll[i] + U - deltas[i] for i in range(m)]
            d = [Dy[i, 0] + U - deltas[i] for i in range(m)]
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
                if f is None:
                    break
                try:
                    dxm = H.solve(arb_mat(N, 1, [-v for v in g]))
                except ZeroDivisionError:
                    break
                dx = [dxm[j, 0].mid() for j in range(N)]
                dec = -sum(g[j] * dx[j] for j in range(N)).mid()
                if not dec.is_finite() or dec < arb("1e-24"):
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
            mu *= 10
        z_kept = [arb(0)] * r
        for k in range(r - 1, -1, -1):
            acc = (x[k] - sum(R[col][k] * z_kept[col] for col in range(k + 1, r))).mid()
            z_kept[k] = (acc / R[k][k]).mid()
        c_arb = [arb(0)] * n
        for k, j in enumerate(kept):
            c_arb[j] = (z_kept[k] / cs[j]).mid()
        return c_arb, x[r].mid(), x[r + 1].mid(), r, float((2 * m / mu).mid())

    # Solve with robust margin -> fast scan gate -> verify_exact_final!
    for it in range(5):
        ts = time.time()
        c_arb, gam_arb, U_arb, r, gap = solve_active(active_list)
        b0_v = c_arb[0] - sum(c_arb[j + 1] / th[j].sin() for j in range(len(th)))
        b_abs = abs(b0_v) + sum(abs(c_arb[j + 1]) / th[j].sin() for j in range(len(th)))
        out_path = HERE / f"rsip_n72_it{it}.json"
        terms_exact = [[t_str, v.str(80, radius=False).strip()] for t_str, v in zip(t_strs, c_arb[1:-1])]
        out_path.write_text(json.dumps(dict(
            name=f'rsip_n72_it{it}', bits=bits, U=float(U_arb.mid()),
            gamma_exact=gam_arb.str(80, radius=False).strip(),
            c0_exact=c_arb[0].str(80, radius=False).strip(),
            w05_exact=c_arb[-1].str(80, radius=False).strip(),
            terms_exact=terms_exact,
        ), indent=2) + "\n")
        vals = eval_rows_lam(scan_list, c_arb, gam_arb)
        mx_v = max(vals); eta_mx = scan_list[vals.index(mx_v)]
        print(f"  [RSIP] it={it} solve={time.time()-ts:.1f}s m={len(active_list)} r={r} gap={gap:.1e} U={float(U_arb.mid()):.15f} mx={float(mx_v.mid()):.15f}@{eta_mx:.5g} |b|1={float(b_abs.mid()):.2e}", flush=True)
        if mx_v > U_target:
            s_pks = [(vals[i], scan_list[i]) for i in range(1, len(scan_list) - 1)
                     if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > U_target
                     and all(abs(scan_list[i] - a) > 1e-5 for a in active_list)]
            s_pks.sort(key=lambda pair: -pair[0])
            if s_pks:
                add_s = [f for _, f in s_pks[:10]]
                print(f"  [RSIP] scan gate adding {len(add_s)} peaks (top={round(s_pks[0][1],4)}:{float(s_pks[0][0].mid()):.10f})", flush=True)
                active_list = sorted(set(active_list + add_s))
                continue
        tv = time.time()
        receipt, peaks = FP.par_verify_final(str(out_path), target, vcfg, workers=workers)
        if not peaks:
            rp = HERE / f"receipt_rsip_n72_{target}.json"
            rp.write_text(json.dumps(receipt, indent=2) + "\n")
            (HERE / 'winner_rsip.json').write_bytes(out_path.read_bytes())
            print(f"  >>> CERTIFIED winner_rsip <= {target} !!! (it={it}, ver={time.time()-tv:.1f}s, total={time.time()-t0:.1f}s) -> {rp.name}", flush=True)
            return
        peaks.sort(key=lambda x: -x[4])
        print(f"  [RSIP] it={it} ver={time.time()-tv:.1f}s fails={len(peaks)} top={[(round(p[3],6), f'{p[4]:.12f}') for p in peaks[:6]]}", flush=True)
        new_pts = []
        for sgn, lvl, idx, pe, plam, pdet in peaks:
            pe = float(pe)
            # If pe landed in a margin zone, double delta there! Otherwise add 1-pt peak!
            hit_margin = False
            for mp in margin_pts:
                if abs(pe - mp) <= 0.004:
                    delta_map[mp] = delta_map[mp] * 3
                    hit_margin = True
            if not hit_margin and all(abs(pe - a) > 1e-8 for a in active_list) and all(abs(pe - p) > 1e-6 for p in new_pts):
                new_pts.append(pe)
        if not new_pts and not any(p[3] > 0 for p in peaks):
            print("  NO TRUE NEW POINTS — STOP", flush=True)
            return
        active_list = sorted(set(active_list + new_pts))


if __name__ == '__main__':
    main()
