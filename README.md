# OPB Problem 13 — Rigorous Upper Bound $c_{\mathrm{BM}} \le 0.038450567$

Self-contained, exact-rational `python-flint` Arb proof bundle establishing the universal quantum backflow constant upper bound
$$c_{\mathrm{BM}} \le 0.038450567$$
with zero floating-point rounding decisions, zero cutoff assumptions, and zero compression errors.

- **Key new operator:** $P_{1/2} = \mathrm{Op}^W((qp)^{-1/2}\mathbf{1}_{q<0,p<0})$ with exact closed-form Mellin fiber $z^{(1/2)}(\eta) = \frac{1-i}{4}\frac{\Gamma((1-i\eta)/4)}{\Gamma((3-i\eta)/4)}$.
- **Improvement over prior record (`#1254`, `0.038450897`):** `-3.300e-07`.
- **Comparison vs. Fewster & Kirk-Karakaya (2025) (`0.038450568`):** strictly below (`-1.000e-09`).
- **Track scope:** Standalone whole-line Track B rigorous Arb proof (legacy v2 `regions_parity` checker has floor `> 0.0385589906`).
- **Triple verification:**
  1. `receipts/receipt_primary.json` — `verify_exact_final.py` (`cauchy_gamma_exact_v2`, 416-bit, extent `2^{70}-1`, 24731 total intervals)
  2. `receipts/receipt_cfg2.json` — `verify_exact_final.py` (`cauchy_gamma_exact_v2`, 480-bit, extent `2^{72}-1`, 7347 total intervals)
  3. `receipts/receipt_independent_ray.json` — `verify_independent_ray_final.py` (`independent_rotated_ray_no_gamma_no_cauchy`, 448-bit, extent `2^{72}-1`, 24827 total intervals)
  4. `receipts/symbol_crosscheck.json` — `crosscheck_v2.py` (256-bit Arb symbol & tail-constant cross-check, 100% `overlap=True`)

## Reproducing Verification

Requires Python 3 and `python-flint` (tested with `python-flint 0.9.0`).

```bash
# 1. Integrity, SHA-256 manifest, schema, and receipt validation
python3 -B verify_bundle.py . 0.038450567

# 2. 20-case adversarial tamper test suite
python3 -B tamper_tests.py .

# 3. Full primary replay (deterministic for any --workers N >= 1)
python3 -B verify_exact_final.py witness.json 0.038450567 '{"bits":416,"order_c":64,"degree":30,"limit":70,"panels":24,"xmax_c":144,"tip_pow":176,"m_pts":128,"n_arc":64}' /tmp/replay_p1.json --workers 16
diff -u receipts/receipt_primary.json /tmp/replay_p1.json

# 4. Full independent non-Gamma rotated-ray replay
python3 -B verify_independent_ray_final.py witness.json 0.038450567 '{"bits":448,"order_c":68,"order_h":48,"degree":32,"limit":72,"panels":24,"xmax_c":152,"tip_pow":184,"tip_pow_h":104,"u_max":12}' /tmp/replay_ray.json --workers 16
diff -u receipts/receipt_independent_ray.json /tmp/replay_ray.json

# 5. Independent symbol & tail-constant cross-check
python3 -B crosscheck_v2.py /tmp/replay_cc.json
```

See [PROOF.md](PROOF.md) for the complete mathematical proof, tail theorems, and scope notes.
