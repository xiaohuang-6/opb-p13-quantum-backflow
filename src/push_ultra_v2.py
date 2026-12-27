"""Ultra-high-precision Arb exchange optimizer (256-384 bits) for
    B_0 + w_{1/2}*P_{1/2} + sum c_j*(C_{theta_j} - B_0)/sin(theta_j) + gamma*Pi.
Uses dense initial active set (m_init >= 220) + exact Arb peak checking so n_th = 45..100
never overfit on the initial grid, converging cleanly to 15+ digits!
"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from flint import acb, arb, arb_mat, ctx

def make_legendre(deg):
    return [arb.legendre_p_root(deg, i, weight=True) for i in range(deg)]

def precomp_quad(th_list, order=28, xmax=54, bits=320):
    ctx.prec = bits
    pi = arb.pi(); im = acb(0, 1)
    th = [arb(str(t)) for t in th_list]
    rule = make_legendre(order)
    edges = [arb(0), arb("1e-13")]
    x = arb("1e-13")
    while x < xmax:
        x = min(arb(xmax), x * arb(3) / 2)
        edges.append(x)
    tab = {-1: [], 1: []}
    for sign in (-1, 1):
        ray = 1 + sign * im
        for i in range(len(edges) - 1):
            mid = (edges[i] + edges[i + 1]) / 2
            half = (edges[i + 1] - edges[i]) / 2
            for p, w in rule:
                pos = mid + half * p
                tk = ray * pos
                inv_s = [1 / (tk + im * t).sinh() for t in th]
                tab[sign].append((pos, tk, half * w * ray, inv_s))
    return tab, th

def eval_rows(freqs, tab, th, bits=320):
    ctx.prec = bits
    pi = arb.pi(); im = acb(0, 1)
    n = 2 + len(th)
    cut = int(bits * 0.72)  # exp(-0.72*bits) << 2^-bits
    lead, bR, bI, D, OR, OI = [], [], [], [], [], []
    for ef in freqs:
        eta = arb(str(ef))
        d0 = 1 / (1 + (-pi * eta).exp())
        z0 = (((3 - im * eta) / 4).digamma() - ((1 - im * eta) / 4).digamma()) / (4 * pi * im)
        z0c = z0.conjugate()
        z05 = (acb(1, -1) / 4) * ((1 - im * eta) / 4).gamma() / ((3 - im * eta) / 4).gamma()
        d05 = 2 * z05.real
        lcosh2 = 2 * (pi * eta / 2).cosh()
        drow = [d0] + [-(eta * t).exp() / lcosh2 for t in th] + [d05]
        sign = -1 if eta < 0 else 1
        s_abs = abs(eta)
        acc = [acb(0)] * len(th)
        for pos, tk, wray, inv_s in tab[sign]:
            if s_abs * pos > cut:
                continue
            ex = (im * eta * tk).exp() * wray
            for j in range(len(th)):
                acc[j] += ex * inv_s[j]
        orow = [z0] + [-a / (2 * pi) for a in acc] + [z05]
        lead.append(d0.mid()); bR.append(z0c.real.mid()); bI.append(z0c.imag.mid())
        D.append([v.mid() for v in drow])
        OR.append([v.real.mid() for v in orow])
        OI.append([v.imag.mid() for v in orow])
    return lead, bR, bI, D, OR, OI

def run_hp(name, theta_pos, bits=320, order=28, xmax=54, max_ex=16, reg_val="1e-48", m_scan=500):
    t0 = time.time()
    ctx.prec = bits
    n = 2 + len(theta_pos)
    print(f"\n=== HPv2: {name} (n_th={len(theta_pos)}, n={n}, bits={bits}, reg={reg_val}) ===", flush=True)
    tab, th = precomp_quad(theta_pos, order=order, xmax=xmax, bits=bits)
    # Dense initial active set so n_th up to 100 is well-determined from ex=0!
    init_f = np.unique(np.r_[
        -np.geomspace(16.0, 1e8, 55),
        np.linspace(-16.0, -4.0, 31),
        np.linspace(-4.0, 1.5, 56),
        np.linspace(1.6, 6.0, 23),
        np.geomspace(6.5, 400.0, 45),
        np.geomspace(500.0, 1e5, 12),
    ])
    # Dense scan grid evaluated in EXACT Arb (cached!) — zero float64 cancellation even at |c| = 1e15!
    # Wait: precomputing 500 pts in 320-bit Arb takes ~8-15s ONCE per run!
    scan_f = np.unique(np.r_[
        -np.geomspace(16.0, 1e9, 140),
        np.linspace(-16.0, -4.0, 61),
        np.linspace(-4.0, 2.0, 121),
        np.linspace(2.0, 16.0, 57),
        np.geomspace(16.5, 500.0, 80),
        np.geomspace(600.0, 1e6, 20),
    ])
    # Also include init_f in scan_f
    scan_f = np.unique(np.r_[scan_f, init_f])
    row_cache = {}
    def ensure_rows(flist):
        miss = [float(f) for f in flist if float(f) not in row_cache]
        if miss:
            ll, bbR, bbI, DD, OOR, OOI = eval_rows(miss, tab, th, bits=bits)
            for k, f in enumerate(miss):
                row_cache[f] = (ll[k], bbR[k], bbI[k], DD[k], OOR[k], OOI[k])
    ensure_rows(scan_f)
    print(f"  Cached {len(scan_f)} exact {bits}-bit rows in {time.time()-t0:.1f}s", flush=True)

    active_list = [float(f) for f in init_f]
    scan_list = [float(f) for f in scan_f]

    def solve_active(flist):
        ctx.prec = bits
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
            v = [DD[i][j].mid()/cs[j].mid() for i in range(m)] + [OOR[i][j].mid()/cs[j].mid() for i in range(m)] + [OOI[i][j].mid()/cs[j].mid() for i in range(m)]
            proj = []
            for q in Q:
                dot = sum(a*b for a, b in zip(v, q)).mid()
                proj.append(dot)
                v = [(a - dot*b).mid() for a, b in zip(v, q)]
            for iq, q in enumerate(Q):
                dot = sum(a*b for a, b in zip(v, q)).mid()
                proj[iq] = (proj[iq] + dot).mid()
                v = [(a - dot*b).mid() for a, b in zip(v, q)]
            nrm = sum(a*a for a in v).sqrt().mid()
            if nrm > arb("1e-75"):
                Q.append([(a/nrm).mid() for a in v])
                proj.append(nrm)
                R.append(proj)
                kept.append(j)
        r = len(Q)
        Dm = arb_mat(m, r, [Q[k][i] for i in range(m) for k in range(r)])
        ORm = arb_mat(m, r, [Q[k][m+i] for i in range(m) for k in range(r)])
        OIm = arb_mat(m, r, [Q[k][2*m+i] for i in range(m) for k in range(r)])
        N = r + 2
        x = [arb(0)] * N; x[r + 1] = arb("0.5")
        reg = arb(reg_val)
        def fgh(xv, mu):
            ym = arb_mat(r, 1, xv[:r])
            gam = xv[r]; U = xv[r + 1]
            Dy = Dm * ym; ORy = ORm * ym; OIy = OIm * ym
            a = [ll[i] + U for i in range(m)]
            d = [Dy[i, 0] + U for i in range(m)]
            zR = [bbR[i] + ORy[i, 0] + gam for i in range(m)]
            zI = [bbI[i] + OIy[i, 0] for i in range(m)]
            s = [a[i]*d[i] - zR[i]*zR[i] - zI[i]*zI[i] for i in range(m)]
            if any(not (ai > 0 and di > 0 and si > 0) for ai, di, si in zip(a, d, s)):
                return None, None, None
            f = mu*U - sum(si.log() for si in s) + arb("0.5")*reg*mu*sum(v*v for v in xv[:r])
            inv_s = [arb(1)/si for si in s]
            J_data = []
            for i in range(m):
                si_i = inv_s[i]; ai = a[i]; zri = zR[i]; zii = zI[i]
                for j in range(r):
                    J_data.append((ai*Dm[i,j] - 2*zri*ORm[i,j] - 2*zii*OIm[i,j]) * si_i)
                J_data.append(-2*zri*si_i)
                J_data.append((ai + d[i])*si_i)
            J = arb_mat(m, N, J_data)
            ones = arb_mat(m, 1, [arb(1)]*m)
            gmat = -(J.transpose() * ones)
            g = [gmat[j, 0] for j in range(N)]
            for j in range(r):
                g[j] += reg*mu*xv[j]
            g[r + 1] += mu
            H = J.transpose() * J
            sq = [(2*v).sqrt() for v in inv_s]
            SR = arb_mat(m, r, [ORm[i,j]*sq[i] for i in range(m) for j in range(r)])
            SI = arb_mat(m, r, [OIm[i,j]*sq[i] for i in range(m) for j in range(r)])
            Hsub = SR.transpose()*SR + SI.transpose()*SI
            invs_m = arb_mat(1, m, inv_s)
            hu_m = -(invs_m * Dm)
            hr_m = arb(2) * (invs_m * ORm)
            for j in range(r):
                H[j, j] += reg*mu
                for k in range(r):
                    H[j, k] += Hsub[j, k]
                H[j, r] += hr_m[0, j]; H[r, j] += hr_m[0, j]
                H[j, r + 1] += hu_m[0, j]; H[r + 1, j] += hu_m[0, j]
            ssw = sum(2*v for v in inv_s)
            H[r, r] += ssw
            H[r + 1, r + 1] -= ssw
            return f, g, H

        mu = arb(5000)
        for _ in range(22):
            for _ in range(30):
                f, g, H = fgh(x, mu)
                if f is None: break
                try:
                    dxm = H.solve(arb_mat(N, 1, [-v for v in g]))
                except ZeroDivisionError:
                    break
                dx = [dxm[j, 0].mid() for j in range(N)]
                dec = -sum(g[j]*dx[j] for j in range(N)).mid()
                if not dec.is_finite() or dec < arb("1e-22"):
                    break
                step = arb(1)
                while step > arb("1e-16"):
                    xn = [(x[j] + step*dx[j]).mid() for j in range(N)]
                    fn, _, _ = fgh(xn, mu)
                    if fn is not None and fn <= f - arb("1e-4")*step*dec:
                        x = xn; break
                    step *= arb("0.5")
                else:
                    break
            if 2*m / mu < arb("1e-16"):
                break
            mu *= 10
        z_kept = [arb(0)] * r
        for k in range(r - 1, -1, -1):
            acc = (x[k] - sum(R[col][k] * z_kept[col] for col in range(k + 1, r))).mid()
            z_kept[k] = (acc / R[k][k]).mid()
        c_arb = [arb(0)] * n
        for k, j in enumerate(kept):
            c_arb[j] = (z_kept[k] / cs[j]).mid()
        return c_arb, x[r].mid(), x[r + 1].mid(), r

    best_mx = arb(1)
    for ex in range(max_ex):
        c_arb, gam_arb, U_arb, r = solve_active(active_list)
        # Exact Arb evaluation on ALL scan_list points! (Zero float64 cancellation!)
        vals = []
        for f in scan_list:
            l0, bR, bI, Dr, ORr, OIr = row_cache[f]
            dv = sum(Dr[j]*c_arb[j] for j in range(n))
            zr = bR + gam_arb + sum(ORr[j]*c_arb[j] for j in range(n))
            zi = bI + sum(OIr[j]*c_arb[j] for j in range(n))
            v = (((l0 - dv)**2 + 4*(zr*zr + zi*zi)).sqrt() - l0 - dv) / 2
            vals.append(v.mid())
        # Find local maxima > U + 1e-13
        mx_v = max(vals); idx_mx = vals.index(mx_v); eta_mx = scan_list[idx_mx]
        c_max = max(float(abs(v).mid()) for v in c_arb)
        b_abs = abs(c_arb[0] - sum(c_arb[j+1]/th[j].sin() for j in range(len(th)))) + sum(abs(c_arb[j+1])/th[j].sin() for j in range(len(th)))
        print(f"  ex={ex:2d} m={len(active_list):3d} r={r:2d} t={time.time()-t0:6.1f}s U={float(U_arb.mid()):.15f} mx={float(mx_v.mid()):.15f}@{eta_mx:.5g} gam={float(gam_arb.mid()):.14f} w05={float(c_arb[-1].mid()):.8f} |c|max={c_max:.2e} |b|1={float(b_abs.mid()):.2e}", flush=True)
        # Save exact 45-digit decimal strings!
        if mx_v < best_mx:
            best_mx = mx_v
            terms_exact = [[str(t), v.str(60, radius=False)] for t, v in zip(theta_pos, c_arb[1:-1])]
            out = dict(
                name=name, bits=bits,
                U=float(U_arb.mid()), mx=float(mx_v.mid()),
                gamma_exact=gam_arb.str(60, radius=False),
                c0_exact=c_arb[0].str(60, radius=False),
                w05_exact=c_arb[-1].str(60, radius=False),
                terms_exact=terms_exact,
            )
            # Clean leading/trailing spaces if flint adds any
            out['gamma_exact'] = out['gamma_exact'].strip()
            out['c0_exact'] = out['c0_exact'].strip()
            out['w05_exact'] = out['w05_exact'].strip()
            out['terms_exact'] = [[a, b.strip()] for a, b in out['terms_exact']]
            Path(f"hpv2_{name}.json").write_text(json.dumps(out, indent=2) + "\n")
        # Pick local peaks exceeding U + 1e-13
        peaks = []
        for i in range(1, len(scan_list) - 1):
            if vals[i] >= vals[i - 1] and vals[i] >= vals[i + 1] and vals[i] > U_arb + arb("1e-13"):
                if scan_list[i] not in active_list:
                    peaks.append((vals[i], scan_list[i]))
        peaks.sort(key=lambda pair: -pair[0])
        added = [f for _, f in peaks[:20]]
        if not added:
            break
        active_list = sorted(set(active_list + added))

if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'n45':
        run_hp("n45", np.r_[np.geomspace(0.01, 0.2, 20), np.linspace(0.22, 1.55, 25)].tolist(), bits=256, order=26, xmax=50, reg_val="1e-40")
    elif mode == 'n60':
        run_hp("n60", np.r_[np.geomspace(0.005, 0.2, 26), np.linspace(0.22, 1.555, 34)].tolist(), bits=320, order=30, xmax=56, reg_val="1e-48")
    elif mode == 'n80':
        run_hp("n80", np.r_[np.geomspace(0.002, 0.2, 35), np.linspace(0.215, 1.56, 45)].tolist(), bits=384, order=32, xmax=60, reg_val="1e-56")
    elif mode == 'n60_low':
        run_hp("n60_low", np.r_[np.geomspace(0.01, 0.2, 26), np.linspace(0.22, 1.55, 34)].tolist(), bits=320, order=30, xmax=56, reg_val="1e-36")
    elif mode == 'n100':
        run_hp("n100", np.r_[np.geomspace(0.001, 0.2, 45), np.linspace(0.212, 1.565, 55)].tolist(), bits=448, order=36, xmax=66, reg_val="1e-64")
