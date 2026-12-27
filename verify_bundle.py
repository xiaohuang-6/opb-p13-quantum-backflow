"""Integrity, receipt, schema, and optional replay verifier for the OPB P13 proof bundle."""
import hashlib
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from flint import arb, ctx


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_exact_fraction(val, label: str) -> Fraction:
    if isinstance(val, str):
        if not val or '[' in val or '+/-' in val or 'nan' in val.lower() or 'inf' in val.lower():
            raise ValueError(f'{label}: non-exact or non-finite string {val!r}')
        return Fraction(val)
    if type(val) not in (int, float) or not math.isfinite(float(val)):
        raise ValueError(f'{label}: invalid numeric value {val!r}')
    return Fraction(float(val))


def parse_arb_ball(val, label: str) -> arb:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f'{label}: expected non-empty Arb string, got {val!r}')
    if 'nan' in val.lower() or 'inf' in val.lower():
        raise ValueError(f'{label}: non-finite Arb string {val!r}')
    x = arb(val)
    if not x.is_finite():
        raise ValueError(f'{label}: non-finite Arb value {x}')
    return x


def check_no_dup_keys(pairs):
    seen = set()
    d = {}
    for k, v in pairs:
        if k in seen:
            raise ValueError(f'duplicate JSON key: {k!r}')
        seen.add(k)
        d[k] = v
    return d


def load_strict_json(path: Path):
    def bad_const(c):
        raise ValueError(f'non-standard JSON constant {c!r} in {path}')
    return json.loads(path.read_text(), object_pairs_hook=check_no_dup_keys, parse_constant=bad_const)


def verify_bundle(root: Path, expected_upper: str = None):
    ctx.prec = 256
    manifest_path = root / 'manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('missing manifest.json')
    manifest = load_strict_json(manifest_path)
    files = manifest.get('files')
    if not isinstance(files, dict) or not files:
        raise ValueError('manifest.json missing non-empty files dict')
    for rel, expected_hash in files.items():
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f'missing manifest file: {rel}')
        actual = sha256_file(fp)
        if actual != expected_hash:
            raise ValueError(f'SHA-256 mismatch for {rel}: expected {expected_hash}, got {actual}')
    # Reject any .pyc files anywhere in bundle
    pyc = list(root.rglob('*.pyc'))
    if pyc:
        raise ValueError(f'unexpected .pyc files: {pyc}')

    # Validate witness.json strictly
    wpath = root / 'witness.json'
    wdata = load_strict_json(wpath)
    w_sha = sha256_file(wpath)
    if 'terms_exact' not in wdata:
        raise ValueError('witness.json missing terms_exact')
    for key in ('gamma_exact', 'c0_exact', 'w05_exact'):
        if key not in wdata:
            raise ValueError(f'witness.json missing {key}')
        parse_exact_fraction(wdata[key], key)
    gam = parse_exact_fraction(wdata['gamma_exact'], 'gamma_exact')
    if gam < 0:
        raise ValueError('gamma_exact must be >= 0')
    terms = wdata['terms_exact']
    if not isinstance(terms, list) or len(terms) == 0:
        raise ValueError('terms_exact must be a non-empty list')
    pi_hi = float(arb.pi().lower())
    seen_th = set()
    for idx, pair in enumerate(terms):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f'terms_exact[{idx}] must be [theta, c]')
        th = parse_exact_fraction(pair[0], f'theta[{idx}]')
        parse_exact_fraction(pair[1], f'c[{idx}]')
        if not (0 < float(th) < pi_hi / 2):
            raise ValueError(f'theta[{idx}]={th} outside (0, pi/2)')
        if th in seen_th:
            raise ValueError(f'duplicate theta[{idx}]={th}')
        seen_th.add(th)

    # Validate receipts
    receipt_specs = manifest.get('receipts')
    if not isinstance(receipt_specs, list) or len(receipt_specs) < 2:
        raise ValueError('manifest must list at least 2 receipts')
    upper_ref = expected_upper or manifest.get('certified_upper')
    if not upper_ref:
        raise ValueError('missing certified_upper')
    if parse_exact_fraction(upper_ref, 'certified_upper') <= gam:
        raise ValueError('certified_upper must exceed gamma_exact')

    for spec in receipt_specs:
        rpath = root / spec['path']
        spath = root / spec['verifier']
        s_sha = sha256_file(spath)
        rdata = load_strict_json(rpath)
        if not isinstance(rdata, list) or len(rdata) != 2:
            raise ValueError(f'{spec["path"]}: expected list of 2 sign entries')
        signs = sorted(e.get('sign') for e in rdata)
        if signs != [-1, 1]:
            raise ValueError(f'{spec["path"]}: signs must be [-1, 1], got {signs}')
        for e in rdata:
            if e.get('sha256') != w_sha:
                raise ValueError(f'{spec["path"]}: witness sha256 mismatch')
            if e.get('source') != s_sha:
                raise ValueError(f'{spec["path"]}: verifier source sha256 mismatch')
            if e.get('upper') != upper_ref:
                raise ValueError(f'{spec["path"]}: upper {e.get("upper")} != {upper_ref}')
            lim = e.get('limit')
            if type(lim) is not int or lim < 1 or e.get('extent') != 2**lim - 1:
                raise ValueError(f'{spec["path"]}: invalid limit/extent')
            if type(e.get('intervals')) is not int or e['intervals'] <= 0:
                raise ValueError(f'{spec["path"]}: invalid intervals')
            for fk in ('finite_first_minor_floor', 'finite_scaled_determinant_floor'):
                if not (parse_arb_ball(e.get(fk), fk) > 0):
                    raise ValueError(f'{spec["path"]}: {fk} not strictly > 0')
            tail = e.get('tail')
            if not isinstance(tail, dict):
                raise ValueError(f'{spec["path"]}: missing tail dict')
            if e['sign'] < 0:
                for tk in ('const_margin', 'lin_coeff', 'lin_net', 'A1'):
                    if not (parse_arb_ball(tail.get(tk), tk) > 0):
                        raise ValueError(f'{spec["path"]}: neg tail {tk} not strictly > 0')
                if 'A2' not in tail:
                    raise ValueError(f'{spec["path"]}: neg tail missing A2')
                parse_arb_ball(tail['A2'], 'A2')
            else:
                if not (parse_arb_ball(tail.get('tail'), 'tail') > 0):
                    raise ValueError(f'{spec["path"]}: pos tail not strictly > 0')
                if not (parse_arb_ball(tail.get('a_low'), 'a_low') + arb(upper_ref) > 0):
                    raise ValueError(f'{spec["path"]}: a_low + U not strictly > 0')
                if not (parse_arb_ball(tail.get('d_low'), 'd_low') + arb(upper_ref) > 0):
                    raise ValueError(f'{spec["path"]}: d_low + U not strictly > 0')
            for qk in ('quadrature_error', 'quadrature_error_c', 'quadrature_error_h'):
                if qk in e:
                    qv = parse_arb_ball(e[qk], qk)
                    if not (qv >= 0):
                        raise ValueError(f'{spec["path"]}: {qk} negative')

    # Validate symbol cross-check
    cc_path = root / 'receipts/symbol_crosscheck.json'
    cc = load_strict_json(cc_path)
    for sec in ('p_half_checks', 'z0_checks', 'ctheta_checks'):
        rows = cc.get(sec)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'symbol_crosscheck missing {sec}')
        for row in rows:
            if row.get('overlap') is not True:
                raise ValueError(f'symbol_crosscheck {sec} overlap != True')
    if not isinstance(cc.get('tail_constant_checks'), list) or not cc['tail_constant_checks']:
        raise ValueError('symbol_crosscheck missing tail_constant_checks')

    return {
        'status': 'OK',
        'certified_upper': upper_ref,
        'witness_sha256': w_sha,
        'num_files_verified': len(files),
        'num_receipts_verified': len(receipt_specs),
        'num_angles': len(terms),
    }


if __name__ == '__main__':
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
    exp = sys.argv[2] if len(sys.argv) > 2 else None
    print(json.dumps(verify_bundle(root, exp), indent=2))
