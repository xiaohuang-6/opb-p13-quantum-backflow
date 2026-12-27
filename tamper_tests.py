"""Adversarial 20-case tamper test suite for the OPB P13 proof bundle."""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_bundle as VB
import verify_exact_final as V


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rehash(root: Path, rel: str):
    mp = root / 'manifest.json'
    m = json.loads(mp.read_text())
    m['files'][rel] = sha(root / rel)
    mp.write_text(json.dumps(m, indent=2) + '\n')


def make_copy(src: Path, dst: Path):
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('.git', '__pycache__', '*.pyc'))


def run_suite(bundle_root: Path):
    tests = []

    def case(name, fn):
        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / 'bundle'
            make_copy(bundle_root, cp)
            try:
                fn(cp)
            except Exception as e:
                tests.append((name, True, f'{type(e).__name__}: {str(e)[:90]}'))
                return
            tests.append((name, False, 'UNEXPECTEDLY PASSED'))

    # 1. Tampered witness byte (unrehashed)
    def t01(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['gamma_exact'] = '0.03845050000000000000000000000000'
        p.write_text(json.dumps(d, indent=2))
        VB.verify_bundle(r)
    case('01_witness_tampered_sha_mismatch', t01)

    # 2. Tampered witness (rehashed -> receipt sha256 mismatch)
    def t02(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['c0_exact'] = '123.456'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('02_witness_rehashed_receipt_mismatch', t02)

    # 3. Arb bracket string in witness
    def t03(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['gamma_exact'] = '[0.03845 +/- 1e-6]'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('03_arb_bracket_in_witness', t03)

    # 4. Non-finite NaN in witness JSON
    def t04(r):
        p = r / 'witness.json'
        txt = p.read_text().replace('"w05_exact":', '"x": NaN, "w05_exact":', 1)
        p.write_text(txt)
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('04_nan_in_witness_json', t04)

    # 5. Theta <= 0
    def t05(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['terms_exact'][0][0] = '0.0'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('05_theta_zero', t05)

    # 6. Theta >= pi/2
    def t06(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['terms_exact'][-1][0] = '1.6'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('06_theta_above_pi_over_2', t06)

    # 7. Duplicate theta
    def t07(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['terms_exact'][1][0] = d['terms_exact'][0][0]
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('07_duplicate_theta', t07)

    # 8. Negative gamma
    def t08(r):
        p = r / 'witness.json'
        d = json.loads(p.read_text())
        d['gamma_exact'] = '-0.001'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'witness.json')
        VB.verify_bundle(r)
    case('08_negative_gamma', t08)

    # 9. Tightened certified_upper <= gamma
    def t09(r):
        mp = r / 'manifest.json'
        m = json.loads(mp.read_text())
        m['certified_upper'] = '0.038450000'
        mp.write_text(json.dumps(m, indent=2))
        VB.verify_bundle(r)
    case('09_tightened_upper_below_gamma', t09)

    # 10. Receipt missing sign=+1
    def t10(r):
        p = r / 'receipts/receipt_primary.json'
        d = [e for e in json.loads(p.read_text()) if e['sign'] == -1]
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('10_receipt_missing_pos_sign', t10)

    # 11. Receipt wrong upper claim
    def t11(r):
        p = r / 'receipts/receipt_primary.json'
        d = json.loads(p.read_text())
        d[0]['upper'] = '0.038450500'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('11_receipt_upper_mismatch', t11)

    # 12. Receipt extent != 2^limit - 1
    def t12(r):
        p = r / 'receipts/receipt_primary.json'
        d = json.loads(p.read_text())
        d[0]['extent'] -= 1
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('12_receipt_extent_gap', t12)

    # 13. Non-positive finite_scaled_determinant_floor
    def t13(r):
        p = r / 'receipts/receipt_primary.json'
        d = json.loads(p.read_text())
        d[0]['finite_scaled_determinant_floor'] = '[-1e-12 +/- 1e-14]'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('13_nonpositive_det_floor', t13)

    # 14. Missing A2 in negative tail receipt
    def t14(r):
        p = r / 'receipts/receipt_primary.json'
        d = json.loads(p.read_text())
        del d[0]['tail']['A2']
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('14_missing_A2_neg_tail', t14)

    # 15. Non-positive lin_net in negative tail
    def t15(r):
        p = r / 'receipts/receipt_primary.json'
        d = json.loads(p.read_text())
        d[0]['tail']['lin_net'] = '0'
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/receipt_primary.json')
        VB.verify_bundle(r)
    case('15_zero_lin_net_neg_tail', t15)

    # 16. Modified verifier source without matching receipt hash
    def t16(r):
        p = r / 'verify_exact_final.py'
        p.write_text(p.read_text() + '\n# tampered\n')
        rehash(r, 'verify_exact_final.py')
        VB.verify_bundle(r)
    case('16_verifier_source_hash_mismatch', t16)

    # 17. Missing receipt file
    def t17(r):
        (r / 'receipts/receipt_independent_ray.json').unlink()
        VB.verify_bundle(r)
    case('17_missing_receipt_file', t17)

    # 18. Symbol crosscheck overlap=False
    def t18(r):
        p = r / 'receipts/symbol_crosscheck.json'
        d = json.loads(p.read_text())
        d['p_half_checks'][0]['overlap'] = False
        p.write_text(json.dumps(d, indent=2))
        rehash(r, 'receipts/symbol_crosscheck.json')
        VB.verify_bundle(r)
    case('18_crosscheck_overlap_false', t18)

    # 19. Stray .pyc file in bundle
    def t19(r):
        (r / 'stray.pyc').write_bytes(b'\x00\x00')
        VB.verify_bundle(r)
    case('19_stray_pyc_rejected', t19)

    # 20. Live verifier rejects tightened impossible bound 0.038400000
    def t20(r):
        V.verify(str(r / 'witness.json'), '0.038400000', -1, bits=256, order_c=24, degree=16, limit=12, panels=4, verbose=False)
    case('20_live_verifier_rejects_0.038400000', t20)

    passed = sum(1 for _, ok, _ in tests if ok)
    for name, ok, msg in tests:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {msg}")
    print(f"TAMPER SUITE: {passed}/{len(tests)} rejected as expected")
    if passed != len(tests):
        sys.exit(1)


if __name__ == '__main__':
    run_suite(Path(sys.argv[1]))
