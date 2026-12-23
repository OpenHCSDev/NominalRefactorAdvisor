"""Check a plan package before handing it to agents, then zip it."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import zipfile
from dataclasses import dataclass

_LINK_RE = re.compile(r'\]\(([^)#\s]+\.md)(?:#([a-z0-9-]+))?\)')
_SURFACE_ID_RE = re.compile(r'([A-Z]+\d+[a-z]?)[-_]')
_ABS_ROW_RE = re.compile(r'^\| \[(A\d+)\]\([^)]*\) \|[^|]*\|([^|]*)\|[^|]*\|([^|]*)\|', re.M)
_LEAK_SUSPECT = re.compile(r'backward|compat\w*|legacy|fallback|byte-identical|read identically|keep reading|remain readable|for now|follow-up|to be safe|first phase|phase 1', re.I)
_LEAK_PROHIBITS = re.compile(r'\b(no|never|not|delete[sd]?|without|revoked|forbid\w*|zero|none|remove[sd]?|ends?|nothing|cannot|there is no|instead of|replac\w*)\b|by another name', re.I)
_HEDGE_RE = re.compile(r'\bprovisional\b|not (independently )?verified|\bunverified\b|do not (claim|interpret|label|treat)|not (yet )?(an? )?(admitted|proof|proven|established|validated|validation|result)\b|remains? (to be|open|unproven|unverified)|\btentative\b|should not be (read|interpreted|taken)|no (run|claim|result) (here )?(establishes|proves|implies)|cannot yet|it is possible that', re.I)

def anchor(heading: str) -> str: return re.sub('[^a-z0-9 -]', '', heading.lower()).strip().replace(' ', '-')

@dataclass(frozen=True)
class PlanPackage:
    root: Path
    docs: dict[str, str]
    @classmethod
    def load(cls, root: Path) -> PlanPackage: return cls(root, {p.name: p.read_text() for p in sorted(root.glob('*.md'))})
    def zip(self, out: Path) -> int:
        ordered = sorted(self.docs, key=lambda n: (n != 'README.md', n))
        with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in ordered: archive.write(self.root / name, f'{self.root.name}/{name}')
        return len(ordered)

def _check_links(pkg: PlanPackage) -> tuple[bool, str]:
    anchors = {n: frozenset(anchor(h) for h in re.findall('^#{1,4} (.+)$', t, re.M)) for n, t in pkg.docs.items()}
    probs = [f'{n}: missing file {tgt}' if tgt not in pkg.docs else f'{n}: missing anchor {tgt}#{frag}'
             for n, t in pkg.docs.items() for tgt, frag in _LINK_RE.findall(t)
             if tgt not in pkg.docs or (frag and frag not in anchors[tgt])]
    return (True, '\n'.join([f'links: {len(probs)} FAILED', *(f'    {p}' for p in probs)])) if probs else (False, 'links: OK')

def _check_leaks(pkg: PlanPackage) -> tuple[bool, str]:
    lines = [f'{n}:{i}: {l.strip()[:110]}' for n, t in pkg.docs.items() for i, l in enumerate(t.splitlines(), 1) if _LEAK_SUSPECT.search(l) and not _LEAK_PROHIBITS.search(l)]
    return (False, '\n'.join([f'leaks: {len(lines)} lines to review', *(f'    {l}' for l in lines[:30])]) if lines else 'leaks: OK')

def _check_consistency(pkg: PlanPackage) -> tuple[bool, str]:
    table_text = next((t for n, t in pkg.docs.items() if re.search('shared.abstractions', n, re.I)), None)
    if table_text is None: return (False, 'consistency: OK')
    by_abs = {r.group(1): frozenset(re.findall(r'\b([A-Z]+\d+)\b', r.group(2) + ' ' + r.group(3))) for r in _ABS_ROW_RE.finditer(table_text)}
    declared = {}
    for n, t in pkg.docs.items():
        if (m := _SURFACE_ID_RE.match(n)) and (hdr := next((l for l in t.splitlines() if l.startswith('**Shared abstractions**')), None)) is not None:
            declared[m.group(1)] = frozenset(re.findall(r'\[(A\d+)\]', hdr))
    probs = [f'{a}: table says {sorted(exp)}, headers say {sorted(hdrs)}' for a, ts in by_abs.items()
             if (exp := ts & declared.keys()) != (hdrs := frozenset(s for s, ab in declared.items() if a in ab))]
    return (True, '\n'.join([f'consistency: {len(probs)} FAILED', *(f'    {p}' for p in probs)])) if probs else (False, 'consistency: OK')

def _check_hedge(pkg: PlanPackage) -> tuple[bool, str]:
    lines = [f'{n}:{i}: {l.strip()[:110]}' for n, t in pkg.docs.items() if n != 'README.md' for i, l in enumerate(t.splitlines(), 1) if _HEDGE_RE.search(l)]
    return (False, '\n'.join([f'hedge: {len(lines)} lines to review', *(f'    {l}' for l in lines[:30])]) if lines else 'hedge: OK')

def _check_style(pkg: PlanPackage) -> tuple[bool, str]:
    lines = [f'{n}:{i}' for n, t in pkg.docs.items() for i, l in enumerate(t.splitlines(), 1) if '—' in l]
    return (False, '\n'.join([f'style: {len(lines)} lines to review', *(f'    {l}' for l in lines[:30])]) if lines else 'style: OK')

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', type=Path)
    ap.add_argument('--zip', type=Path)
    args = ap.parse_args()
    pkg = PlanPackage.load(args.dir)
    results = [fn(pkg) for fn in (_check_links, _check_leaks, _check_consistency, _check_hedge, _check_style)]
    for _, rendered in results: print(rendered)
    if args.zip: print(f'zipped {pkg.zip(args.zip)} files to {args.zip}')
    return 1 if any(failed for failed, _ in results) else 0
if __name__ == '__main__': raise SystemExit(main())
