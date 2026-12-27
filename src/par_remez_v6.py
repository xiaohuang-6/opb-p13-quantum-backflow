"""Rock-solid parallel true-peak Remez solver (par_remez_v6.py).

Uses remez_v3's well-conditioned init_f in Stage 1 (which cleanly hits 0.0384505665 / 5659 / 5656
with minimal |b|1 = 9e24 / 1.1e28 / 1.1e31), adds exact D(eta) dip-killing only once U > 0.0384505,
and then runs 16-core parallel verify_exact_v2.py with true-peak selection inside failing intervals!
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
import par_remez_v4 as V4


def run_v6(name, theta_pos, target, *, bits, order, xmax, reg_val, vcfg, workers=16, max_s1=14, max_vloop=16):
    t0 = time.time()
    ctx.prec = bits
    n = 2 + len(theta_pos)
    print(f"\n=== PAR_REMEZ_V6 {name} target={target} (n_th={len(theta_pos)}, bits={bits}, reg={reg_val}) ===", flush=True)
    tab, th = P2.precomp_quad(theta_pos, order=order, xmax=xmax, bits=bits)
    # Exact well-conditioned init_f from remez_v3!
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
    d_check_grid = np.r_[np.linspace(1.0, 40.0, 1561), np.geomspace(40.2, 500.0, 200)]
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
    print(f"  Cached {len(scan_list)} exact {bits}-bit rows (init={len(active_list)}) in {time.time()-t0:.1f}s", flush=True)
    out_path = HERE / f"v6_{name}.json"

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
        return c_arb, x[r].mid(), x[r + 1].mid(), r, float((2 * m / mu).mid())

    def eval_scan(c_arb, gam_arb):
        vals = []
        for f in scan_list:
            l0, bR, bI, Dr, ORr, OIr = row_cache[f]
            dv = sum(Dr[j] * c_arb[j] for j in range(n))
            zr = bR + gam_arb + sum(ORr[j] * c_arb[j] for j in range(n))
            zi = bI + sum(OIr[j] * c_arb[j] for j in range(n))
            v = (((l0 - dv)**2 + 4 * (zr * zr + zi * zi)).sqrt() - l0 - dv) / 2
            vals.append(v.mid())
        return vals

    def find_d_dips(c_arb, w_arb):
        ctx.prec = bits
        pi_v = arb.pi()
        rt2_v = arb(2).sqrt()
        vals_d = []
        for ef in d_check_grid:
            eta = arb(str(float(ef)))
            d0 = 1 / (1 + (-pi_v * eta).exp())
            D = c_arb[0] * d0 - sum((c_arb[j + 1] * (eta * th[j]).exp() / (2 * (pi_v * eta / 2).cosh()) for j in range(len(th))), arb(0))
            if w_arb != 0:
                D += w_arb * (rt2_v / eta.sqrt())
            vals_d.append(float(D.mid()))
        dips = []
        for i in range(1, len(vals_d) - 1):
            if vals_d[i] < vals_d[i - 1] and vals_d[i] < vals_d[i + 1] and vals_d[i] < -0.036:
                ef = float(d_check_grid[i])
                if all(abs(ef - a) > 1e-4 for a in active_list):
                    dips.append((vals_d[i], ef))
        dips.sort(key=lambda pair: pair[0])
        return [ef for _, ef in dips[:12]]

    def save_sol(c_arb, gam_arb, U_arb):
        terms_exact = [[str(t), v.str(80, radius=False).strip()] for t, v in zip(theta_pos, c_arb[1:-1])]
        out = dict(
            name=name, bits=bits, U=float(U_arb.mid()),
            gamma_exact=gam_arb.str(80, radius=False).strip(),
            c0_exact=c_arb[0].str(80, radius=False).strip(),
            w05_exact=c_arb[-1].str(80, radius=False).strip(),
            terms_exact=terms_exact,
        )
        out_path.write_text(json.dumps(out, indent=2) + "\n")

    # Stage 1: Exact remez_v3 exchange + D-dip killing once converged near U > 0.0384505!
    for ex in range(max_s1):
        ts = time.time()
        c_arb, gam_arb, U_arb, r, gap = solve_active(active_list)
        vals = eval_scan(c_arb, gam_arb)
        mx_v = max(vals); eta_mx = scan_list[vals.index(mx_v)]
        b0_v = c_arb[0] - sum(c_arb[j + 1] / th[j].sin() for j in range(len(th)))
        b_abs = abs(b0_v) + sum(abs(c_arb[j + 1]) / th[j].sin() for j in range(len(th)))
        save_sol(c_arb, gam_arb, U_arb)
        d_dips = find_d_dips(c_arb, c_arb[-1]) if float(U_arb.mid()) > 0.0384505 else []
        print(f"  [S1] ex={ex} solve={time.time()-ts:.1f}s m={len(active_list)} r={r} gap={gap:.1e} U={float(U_arb.mid()):.15f} mx={float(mx_v.mid()):.15f}@{eta_mx:.5g} b0={float(b0_v.mid()):+.4f} w05={float(c_arb[-1].mid()):.8f} |b|1={float(b_abs.mid()):.2e} d_dips={len(d_dips)}{[round(x,3) for x in d_dips[:4]]}", flush=True)
        peaks = []
        for i in range(1, len(scan_list) - 1):
            if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > U_arb + arb("1e-13"):
                if scan_list[i] not in active_list:
                    peaks.append((vals[i], scan_list[i]))
        peaks.sort(key=lambda pair: -pair[0])
        added = [f for _, f in peaks[:20]] + d_dips
        dedup = []
        for f in added:
            if all(abs(f - a) > 1e-6 for a in active_list) and all(abs(f - d) > 1e-4 for d in dedup):
                dedup.append(float(f))
        if not dedup:
            break
        active_list = sorted(set(active_list + dedup))

    # Stage 2: Parallel exact verifier-in-the-loop with true-peak selection!
    for vloop in range(max_vloop):
        tv = time.time()
        try:
            receipt, peaks = V4.par_verify(str(out_path), target, vcfg, workers=workers)
        except ArithmeticError as e:
            print(f"  [S2] vloop={vloop} TAIL ERROR: {e}", flush=True)
            if "pos tail" in str(e) and vcfg['limit'] < 106:
                vcfg['limit'] += 4
                continue
            return
        if not peaks:
            rp = HERE / f"receipt_v6_{name}_{target}.json"
            rp.write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"  >>> CERTIFIED {name} <= {target} !!! (ver={time.time()-tv:.1f}s, total={time.time()-t0:.1f}s) -> {rp.name}", flush=True)
            return
        peaks.sort(key=lambda x: -x[4])
        new_pts = []
        for sgn, lvl, idx, pe, plam, pdet in peaks:
            if all(abs(pe - a) > 1e-10 for a in active_list) and all(abs(pe - p) > 1e-6 for p in new_pts):
                new_pts.append(float(pe))
        print(f"  [S2] vloop={vloop} ver={time.time()-tv:.1f}s fails={len(peaks)} adding {len(new_pts)} TRUE peaks: {[(round(p[3],4), f'{p[4]:.12f}') for p in peaks[:8]]}", flush=True)
        if not new_pts:
            print("  NO NEW PEAKS — STOP", flush=True)
            return
        active_list = sorted(set(active_list + new_pts))
        ts = time.time()
        c_arb, gam_arb, U_arb, r, gap = solve_active(active_list)
        b0_v = c_arb[0] - sum(c_arb[j + 1] / th[j].sin() for j in range(len(th)))
        b_abs = abs(b0_v) + sum(abs(c_arb[j + 1]) / th[j].sin() for j in range(len(th)))
        save_sol(c_arb, gam_arb, U_arb)
        print(f"  [S2] re-solve={time.time()-ts:.1f}s m={len(active_list)} r={r} gap={gap:.1e} U={float(U_arb.mid()):.15f} |b|1={float(b_abs.mid()):.2e}", flush=True)


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'n60':
        run_v6("n60", np.r_[np.geomspace(0.005, 0.2, 26), np.linspace(0.22, 1.555, 34)].tolist(),
               "0.038450569", bits=352, order=48, xmax=84, reg_val="1e-48", workers=16,
               vcfg=dict(bits=352, order_c=56, degree=26, limit=62, panels=8, xmax_c=128, tip_pow=152, m_pts=120, n_arc=60))
    elif mode == 'n72':
        run_v6("n72", np.r_[np.geomspace(0.004, 0.2, 31), np.linspace(0.215, 1.56, 41)].tolist(),
               "0.038450567", bits=384, order=54, xmax=96, reg_val="1e-54", workers=16,
               vcfg=dict(bits=384, order_c=60, degree=26, limit=70, panels=8, xmax_c=136, tip_pow=168, m_pts=120, n_arc=60))
    elif mode == 'n80':
        run_v6("n80", np.r_[np.geomspace(0.002, 0.2, 35), np.linspace(0.215, 1.56, 45)].tolist(),
               "0.038450566", bits=416, order=60, xmax=108, reg_val="1e-56", workers=16,
               vcfg=dict(bits=416, order_c=68, degree=28, limit=78, panels=8, xmax_c=144, tip_pow=184, m_pts=120, n_arc=60))
    elif mode == 'n90':
        run_v6("n90", np.r_[np.geomspace(0.0015, 0.2, 40), np.linspace(0.212, 1.562, 50)].tolist(),
               "0.038450566", bits=448, order=68, xmax=120, reg_val="1e-60", workers=16,
               vcfg=dict(bits=448, order_c=76, degree=28, limit=86, panels=8, xmax_c=156, tip_pow=200, m_pts=120, n_arc=60))
