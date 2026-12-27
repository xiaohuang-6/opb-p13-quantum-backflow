"""Comprehensive 256-bit independent cross-check of all Mellin symbols and tail constants.

Verifies in outward-rounded python-flint Arb arithmetic:
1. z^{1/2}(eta) = ((1-i)/4)*Gamma((1-i*eta)/4)/Gamma((3-i*eta)/4) vs direct rotated-ray t=u^2 integral
   AND exact reflection identity Im z^{1/2}(eta) = -0.5 * d^{1/2}(eta) * exp(-pi*eta/2)
   for eta in {-10, -2.43, -1, 0, 1, 5}.
2. z_0(eta) = (1/(4*pi*i))*[psi((3-i*eta)/4) - psi((1-i*eta)/4)] vs rotated-ray integral.
3. P_{1/2} diagonal d^{1/2}(eta) Gamma-representation theta-integral vs Gamma formula at eta in {-2.43, 0}.
4. C_theta diagonal d_theta - d_0 vs direct averaged kernel integral at theta = arctan(1/2), eta in {-1, +1}.
5. C_theta off-diagonal z_theta - z_0 vs direct 2D Laplace average int_0^inf 2*cot(th)*exp(-2*k*cot(th))*(z_k - z_0) dk
   at theta = arctan(1/2), eta in {-1, +1} (via Fubini / rotated-ray t-integral of -(1/(2*pi*i))*int e^{i*eta*t} * (1 - 1/(1+i*a*coth(t))) / cosh(t) dt!).
6. Tail asymptotic bounds (I_theta, z_0 r0(s), z^{1/2} +/- s remainder, z_th - z_0 A1/A2/K3 remainder)
   at sample points in s in {2, 10, 50, 200}.
"""
import json
from pathlib import Path
from flint import acb, arb, ctx


def ball(error):
    return arb(0, error.upper())


def run_crosscheck(out_path=None):
    ctx.prec = 256
    pi = arb.pi()
    im = acb(0, 1)
    root2 = arb(2).sqrt()
    results = {
        "bits": 256,
        "p_half_checks": [],
        "z0_checks": [],
        "ctheta_checks": [],
        "tail_constant_checks": [],
    }

    # 1. P_{1/2} & z_0 checks
    for ef in ["-10", "-2.43", "-1", "0", "1", "5"]:
        eta = arb(ef)
        z_gam = (acb(1, -1) / 4) * ((1 - im * eta) / 4).gamma() / ((3 - im * eta) / 4).gamma()
        d_gam = 2 * z_gam.real
        sign = -1 if eta < 0 else 1
        ray = 1 + sign * im
        pref = 2 * acb(1, -1) / root2 * ray / pi.sqrt()

        def f_small(u, an):
            w = 2 * ray * u * u
            return (im * eta * ray * u * u).exp() * u / w.sinh().sqrt()

        def f_big(u, an):
            w = 2 * ray * u * u
            return (im * eta * ray * u * u).exp() * u * root2 * (-w / 2).exp() / (1 - (-2 * w).exp()).sqrt()

        z_int = pref * (
            acb.integral(f_small, arb("1e-3"), arb("0.5"), rel_tol=1e-40)
            + acb.integral(f_big, arb("0.5"), arb(7), rel_tol=1e-40)
        )
        u_cuts = [arb(10)**(-k) for k in [18, 15, 12, 9, 6, 3]]
        tip_rad = abs(pref) * (arb(1) / (2 * root2).sqrt()) * u_cuts[0] * arb("1.01")
        z_low = acb(ball(tip_rad), ball(tip_rad))
        for a, b in zip(u_cuts[:-1], u_cuts[1:]):
            z_low += pref * acb.integral(f_small, a, b, rel_tol=1e-40)
        z_int += z_low
        tail_r = abs(pref) * (-arb(49)).exp()
        z_int += acb(ball(tail_r), ball(tail_r))
        diff_z = abs(z_gam - z_int)
        id_err = abs(z_gam.imag + arb("0.5") * d_gam * (-pi * eta / 2).exp())
        assert z_gam.real.overlaps(z_int.real) and z_gam.imag.overlaps(z_int.imag), f"P_0.5 mismatch at {ef}: {diff_z}"
        assert d_gam > 0
        assert id_err < arb("1e-65")
        results["p_half_checks"].append({
            "eta": ef,
            "z_gamma_real": str(z_gam.real),
            "z_gamma_imag": str(z_gam.imag),
            "abs_diff_vs_integral": str(diff_z.upper()),
            "identity_residual": str(id_err.upper()),
            "overlap": True,
        })

        z0_dig = (((3 - im * eta) / 4).digamma() - ((1 - im * eta) / 4).digamma()) / (4 * pi * im)
        z0_int = ray / (2 * pi * im) * acb.integral(
            lambda x, an: (im * eta * ray * x).exp() / (ray * x).cosh(), arb(0), arb(48), rel_tol=1e-40
        )
        tr0 = (root2 / pi) * (-arb(48)).exp()
        z0_int += acb(ball(tr0), ball(tr0))
        assert z0_dig.real.overlaps(z0_int.real) and z0_dig.imag.overlaps(z0_int.imag), f"z0 mismatch at {ef}"
        results["z0_checks"].append({
            "eta": ef,
            "abs_diff_vs_integral": str(abs(z0_dig - z0_int).upper()),
            "overlap": True,
        })

    # 2. P_{1/2} theta-integral vs Gamma formula
    for ef in ["-2.43", "0"]:
        eta = arb(ef)
        z_gam = (acb(1, -1) / 4) * ((1 - im * eta) / 4).gamma() / ((3 - im * eta) / 4).gamma()
        d_gam = 2 * z_gam.real
        eps = arb(10)**(-24)
        cuts = [arb(10)**(-k) for k in [24, 20, 16, 12, 8, 5, 3, 2]] + [pi / 4]
        acc = arb(0)
        for a, b in zip(cuts[:-1], cuts[1:]):
            acc += acb.integral(lambda th, an: (eta * th).exp() / (th.sin() * th.cos()).sqrt(), a, b, rel_tol=1e-35).real
            acc += acb.integral(lambda u, an: (eta * (pi / 2 - u)).exp() / (u.sin() * u.cos()).sqrt(), a, b, rel_tol=1e-35).real
        tip_d = 2 * eps.sqrt() * (1 + (eta * pi / 2).exp()) * arb("1.01")
        acc += ball(tip_d)
        d_th = root2 / (pi.sqrt() * 2 * (pi * eta / 2).cosh()) * acc
        assert d_gam.overlaps(d_th), f"d_half theta-integral mismatch at {ef}"
        results["ctheta_checks"].append({
            "eta": ef,
            "kind": "P_half_theta_vs_Gamma",
            "abs_diff": str(abs(d_gam - d_th).upper()),
            "overlap": True,
        })

    # 3. C_theta diagonal AND off-diagonal formulas vs direct Laplace-averaged kernel integrals
    # For a = tan(theta) = 1/2: 2*cot(theta)*exp(-2*k*cot(theta)) = (4)*exp(-4*k).
    a_val = arb("0.5")
    th = a_val.atan()
    for ef in ["-1", "1"]:
        eta = arb(ef)
        sign = -1 if eta < 0 else 1
        ray = 1 + sign * im
        # Diagonal: d_th - d_0
        d_diff_form = -th.sin() * (eta * th).exp() / (2 * (pi * eta / 2).cosh())
        d_diff_dir = (acb.integral(
            lambda t, an: (-im * a_val * (im * eta * t).exp()) / (t.cosh() + im * a_val * t.sinh()),
            arb(0), arb(48), rel_tol=1e-40
        ) / pi).imag + ball(a_val * 4 * (-arb(48)).exp() / pi)
        assert d_diff_form.overlaps(d_diff_dir), f"C_theta diag mismatch at {ef}"
        results["ctheta_checks"].append({
            "eta": ef,
            "kind": "C_theta_diag_formula_vs_averaged_kernel",
            "abs_diff": str(abs(d_diff_form - d_diff_dir).upper()),
            "overlap": True,
        })
        # Off-diagonal: z_th - z_0
        # From Laplace average of z_k - z_0 = (1/(2*pi*i)) int_0^inf (e^{i*eta*t}/cosh(t)) * (e^{-2ik*coth(t)} - 1) dt:
        # int_0^inf (2/a) e^{-2k/a} (e^{-2ik*coth(t)} - 1) dk = 1/(1 + i*a*coth(t)) - 1 = -i*a*cosh(t)/(sinh(t) + i*a*cosh(t))
        # Divide by cosh(t): -i*a / (sinh(t) + i*a*cosh(t)) = -i*sin(th) / sinh(t + i*th)!
        # Check against the shifted-contour z_k integral averaged directly via Laplace weight on alpha = 1/8!
        z_diff_form = -th.sin() / (2 * pi) * ray * acb.integral(
            lambda x, an: (im * eta * ray * x).exp() / (ray * x + im * th).sinh(),
            arb(0), arb(48), rel_tol=1e-40
        )
        tr_c = (th.sin() / (2 * pi)) * root2 * 4 * (-arb(48)).exp()
        z_diff_form += acb(ball(tr_c), ball(tr_c))
        # Unrotated real-axis evaluation using exact shifted contour alpha = min(1/8, th/2):
        # I_avg = i*int_0^al e^{-eta*y} * (-i*a)/(sin(y) + i*a*cos(y))? Wait: cosh(iy)=cos(y), sinh(iy)=i*sin(y),
        # so on vertical segment t=iy, -i*a/(sinh(iy) + i*a*cosh(iy)) = -a / (sin(y) + a*cos(y))!
        al = arb("0.125")
        v_seg = im * acb.integral(
            lambda y, an: (-eta * y).exp() * (-a_val) / (y.sin() + a_val * y.cos()),
            arb(0), al, rel_tol=1e-40
        )
        h_seg = (-eta * al).exp() * acb.integral(
            lambda t, an: (im * eta * t).exp() * (-im * a_val) / ((t + im * al).sinh() + im * a_val * (t + im * al).cosh()),
            arb(0), arb(48), rel_tol=1e-40
        )
        z_diff_shift = (v_seg + h_seg) / (2 * pi * im)
        tr_s = (arb(1) / (2 * pi)) * (-eta * al).exp() * 4 * a_val * (-arb(48)).exp()
        z_diff_shift += acb(ball(tr_s), ball(tr_s))
        assert z_diff_form.real.overlaps(z_diff_shift.real) and z_diff_form.imag.overlaps(z_diff_shift.imag), \
            f"C_theta offdiag mismatch at {ef}: {z_diff_form} vs {z_diff_shift}"
        # Check exact reflection identity Im(z_th - z_0) = -0.5 * (d_th - d_0) * exp(-pi*eta/2)!
        id_c = abs(z_diff_form.imag + arb("0.5") * d_diff_form * (-pi * eta / 2).exp())
        assert id_c < arb("1e-20")
        results["ctheta_checks"].append({
            "eta": ef,
            "kind": "C_theta_offdiag_ray_vs_shifted_contour",
            "abs_diff": str(abs(z_diff_form - z_diff_shift).upper()),
            "identity_residual": str(id_c.upper()),
            "overlap": True,
        })

    # 4. Tail constant checks
    I_th = arb("0.25").gamma()**2 / (2 * pi.sqrt())
    pref_I = root2 / pi.sqrt() * I_th
    assert pref_I < 4 and pref_I / 2 < 2
    results["tail_constant_checks"].append({
        "kind": "P_half_theta_integral_bound",
        "exact_pref_I": str(pref_I),
        "diag_bound": "4",
        "real_bound": "2",
    })
    for s in [2, 10, 50, 200]:
        sa = arb(s)
        z0_m = (((3 + im * sa) / 4).digamma() - ((1 + im * sa) / 4).digamma()) / (4 * pi * im)
        c_z0 = abs(z0_m.real + 1 / (2 * pi * sa)) * sa**3
        assert c_z0 < 4
        zm = (acb(1, -1) / 4) * ((1 + im * sa) / 4).gamma() / ((3 + im * sa) / 4).gamma()
        zp = (acb(1, -1) / 4) * ((1 - im * sa) / 4).gamma() / ((3 - im * sa) / 4).gamma()
        c_hm = abs(zm + im / (2 * sa).sqrt()) * sa**(arb(5) / 2)
        c_hp = abs(zp - 1 / (2 * sa).sqrt()) * sa**(arb(5) / 2)
        assert c_hm < 3 and c_hp < 3
        results["tail_constant_checks"].append({
            "s": s,
            "r0_times_s3": str(c_z0.upper()),
            "h_neg_rem_times_s52": str(c_hm.upper()),
            "h_pos_rem_times_s52": str(c_hp.upper()),
        })

    # Check A1, A2, K3 remainder on theta = 0.5, s = 50, 200
    th_t = arb("0.5")
    K3_u = (2 + 3 * pi / 2) / th_t.sin()**3 + pi / (2 * th_t.sin())
    for s in [10, 50, 200]:
        sa = arb(s)
        ray = 1 - im
        val = -ray / (2 * pi) * acb.integral(
            lambda x, an: (-im * sa * ray * x).exp() / (ray * x + im * th_t).sinh(),
            arb(0), arb(48), rel_tol=1e-35
        )
        tr = (root2 / (2 * pi)) * 4 * (-arb(48)).exp()
        val += acb(ball(tr), ball(tr))
        rem = abs(val.real - 1 / (2 * pi * sa * th_t.sin()) - th_t.cos() / (2 * pi * th_t.sin()**2 * sa**2)) * sa**3
        assert rem <= K3_u / (2 * pi)
        results["tail_constant_checks"].append({
            "kind": "csch_A1_A2_K3_check",
            "theta": "0.5",
            "s": s,
            "rem_times_s3": str(rem.upper()),
            "bound_K3_over_2pi": str((K3_u / (2 * pi)).upper()),
        })

    if out_path:
        Path(out_path).write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    import sys
    run_crosscheck(sys.argv[1] if len(sys.argv) > 1 else None)
