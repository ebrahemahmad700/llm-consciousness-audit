"""Reference implementation of the indicator-audit algorithm (Algorithm 1 in the paper).

Model
  indicators i, each with features F(i); one feature is the core (the mechanism).
  entailment DAG E (i -> j means "i entails j"), from Butlin et al. 2025, Table 1.
  feature status s(f) in {P, W, A, X, ?}:
      P present in canonical form, W present only in weakened / non-canonical form,
      A absent, X excluded by the architecture's construction, ? unestablished.
  evidence grade in {A, B, C, D} (A strongest); a feature's support gamma(f) is the
      best grade among the evidence items for its status (alternatives: max);
      evidence about a structure targeted by training is lowered one grade.
  conflict resolution (Sect. 3.2): this function accepts one pre-resolved status per
      feature. Assessors apply the paper's conflict-resolution rule before entering
      findings: if admitted sources support conflicting statuses for the same feature,
      the higher-grade source governs; if conflicting sources share the same grade,
      the feature is coded '?' (Unestablished) and the disagreement is logged externally.
  reading rho in {lenient, strict}: how an entailed indicator j with v(j) = N enters i
      (lenient: as an absent feature A; strict: as an excluded requirement X).

Verdict rule (features incl. implicit entailed features)
      N  if core in {A, X} or any feature is X
      M  if every feature is P
      Pt if core in {P, W}
      U  otherwise (core unestablished)
Grade rule: G(i) = min over asserted features (status != ?) of gamma(f)  (conjunction: min)
"""
import random, itertools, json, sys

GRADES = 'ABCD'                              # A best
def gmin(gs): return max(gs, key=GRADES.index) if gs else None      # weakest
def gmax(gs): return min(gs, key=GRADES.index) if gs else None      # strongest
def lower(g): return GRADES[min(GRADES.index(g) + 1, 3)]

def topo(inds, ent):
    order, seen, tmp = [], set(), set()
    def visit(i):
        if i in seen: return
        if i in tmp: raise ValueError('entailment cycle at ' + i)
        tmp.add(i)
        for j in ent.get(i, []): visit(j)
        tmp.discard(i); seen.add(i); order.append(i)
    for i in inds: visit(i)
    return order                              # entailed indicators first

def audit(inds, ent, findings, rho='lenient', allowed=GRADES, targeted=frozenset()):
    """Aggregate pre-resolved feature findings into indicator verdicts and grades.

    inds: {i: [feature names], first = core}.
    findings: {(i, f): (status, [(grade, tag), ...])}, one preassigned status per feature.
      Assessors resolve conflicting primary sources before calling audit() using Sect. 3.2:
      higher-grade source governs; equal-grade conflict is entered as ('?', []).
    """
    v, G, absent = {}, {}, {}
    for i in topo(list(inds), ent):
        feats = []
        for k, f in enumerate(inds[i]):
            st, items = findings.get((i, f), ('?', []))
            grades = [lower(g) if tag in targeted and g in 'BC' else g for g, tag in items]
            grades = [g for g in grades if g in allowed]
            if st != '?' and not grades: st = '?'          # status no longer supported
            feats.append((f, st, gmax(grades), k == 0))
        for j in ent.get(i, []):
            st = {'M': 'P', 'Pt': 'W', 'U': '?', 'N': 'A' if rho == 'lenient' else 'X'}[v[j]]
            feats.append(('entailed ' + j, st, G[j], False))
        core = feats[0][1]
        if core in 'AX' or any(s == 'X' for _, s, _, _ in feats): verdict = 'N'
        elif all(s == 'P' for _, s, _, _ in feats): verdict = 'M'
        elif core in 'PW': verdict = 'Pt'
        else: verdict = 'U'
        asserted = [g for _, s, g, _ in feats if s != '?' and g]
        if verdict == 'N':   # a negative verdict rests on the feature(s) that make it negative
            neg = [g for _, s, g, c in feats if (s == 'X' or (c and s in 'AX')) and g]
            asserted = [gmax(neg)] if neg else asserted
        v[i], G[i] = verdict, (gmin(asserted) if verdict != 'U' else None)
        absent[i] = [f for f, s, _, _ in feats if s in 'WAX?']
    return v, G, absent

# ---------------------------------------------------------------- indicators
IND = {
 'GWT-1': ['modules', 'specialised', 'parallel'],
 'GWT-2': ['limited-capacity workspace', 'bottleneck', 'selective attention for entry'],
 'GWT-3': ['workspace contents available to all modules'],
 'GWT-4': ['state-dependent attention', 'successive querying of modules'],
 'RPT-1': ['algorithmic recurrence'],
 'HOT-2': ['monitor of own representations', 'discriminates reliable from unreliable states'],
}
ENT = {'GWT-3': ['RPT-1'], 'GWT-4': ['RPT-1']}     # explicit "entail" statements, Butlin et al. 2025 Table 1
GWT_RPT = ['GWT-1', 'GWT-2', 'GWT-3', 'GWT-4', 'RPT-1']

def F(d): return {k: (v[0], [(g, v[2] if len(v) > 2 else '') for g in v[1]]) for k, v in d.items()}

SYSTEMS = {
 # this paper's worked audit of Claude Sonnet 4.5 (Tables 2 and 3)
 'Claude (2026)': F({
   ('GWT-1', 'modules'): ('W', 'C', 'circuits'), ('GWT-1', 'specialised'): ('W', 'C', 'circuits'),
   ('GWT-1', 'parallel'): ('P', 'A'),
   ('GWT-2', 'limited-capacity workspace'): ('W', 'C', 'jspace'),
   ('GWT-2', 'bottleneck'): ('?', ''), ('GWT-2', 'selective attention for entry'): ('?', ''),
   ('GWT-3', 'workspace contents available to all modules'): ('W', 'C', 'jspace'),
   ('GWT-4', 'state-dependent attention'): ('?', ''), ('GWT-4', 'successive querying of modules'): ('?', ''),
   ('RPT-1', 'algorithmic recurrence'): ('X', 'A'),
   ('HOT-2', 'monitor of own representations'): ('?', ''),
   ('HOT-2', 'discriminates reliable from unreliable states'): ('?', ''),
 }),
 # negative control: a single feedforward network without modules, workspace or loops
 'Feedforward control': F({
   ('GWT-1', 'modules'): ('X', 'A'), ('GWT-2', 'limited-capacity workspace'): ('X', 'A'),
   ('GWT-3', 'workspace contents available to all modules'): ('X', 'A'),
   ('GWT-4', 'state-dependent attention'): ('X', 'A'), ('RPT-1', 'algorithmic recurrence'): ('X', 'A'),
 }),
 # Butlin et al. 2023, pp. 59-60 (Perceiver IO, multi-encoder configuration)
 'Perceiver IO (2023 study)': F({
   ('GWT-1', 'modules'): ('P', 'A'), ('GWT-1', 'specialised'): ('P', 'A'), ('GWT-1', 'parallel'): ('P', 'A'),
   ('GWT-2', 'limited-capacity workspace'): ('P', 'A'), ('GWT-2', 'bottleneck'): ('P', 'A'),
   ('GWT-2', 'selective attention for entry'): ('P', 'A'),
   ('GWT-3', 'workspace contents available to all modules'): ('A', 'A'),
   ('GWT-4', 'state-dependent attention'): ('P', 'A'), ('GWT-4', 'successive querying of modules'): ('W', 'A'),
 }),
 # Butlin et al. 2023, pp. 58-59 (Transformer LLMs, residual-stream argument)
 'Transformer LLM (2023 study)': F({
   ('GWT-1', 'modules'): ('W', 'A'), ('GWT-1', 'parallel'): ('P', 'A'),
   ('GWT-2', 'limited-capacity workspace'): ('A', 'A'),
   ('GWT-3', 'workspace contents available to all modules'): ('A', 'A'),
   ('GWT-4', 'state-dependent attention'): ('W', 'A'),
   ('RPT-1', 'algorithmic recurrence'): ('X', 'A'),
 }),
 # Goyal et al. 2022, RIMs + shared workspace: construction-level facts only
 'RIMs + shared workspace': F({
   ('GWT-1', 'modules'): ('P', 'A'), ('GWT-1', 'parallel'): ('P', 'A'),
   ('GWT-2', 'limited-capacity workspace'): ('P', 'A'), ('GWT-2', 'bottleneck'): ('P', 'A'),
   ('GWT-2', 'selective attention for entry'): ('P', 'A'),
   ('GWT-3', 'workspace contents available to all modules'): ('P', 'A'),
   ('GWT-4', 'state-dependent attention'): ('P', 'A'),
   ('RPT-1', 'algorithmic recurrence'): ('P', 'A'),
 }),
}
# reference judgements: Butlin et al. 2023 (Perceiver, Transformer) and design expectation (control)
REFERENCE = {
 'Feedforward control': {i: {'N'} for i in GWT_RPT},
 'Perceiver IO (2023 study)': {'GWT-1': {'M'}, 'GWT-2': {'M'}, 'GWT-3': {'N'}, 'GWT-4': {'Pt'}},
 'Transformer LLM (2023 study)': {'GWT-1': {'Pt', 'U', 'N'}, 'GWT-2': {'Pt', 'U', 'N'}, 'GWT-3': {'Pt', 'U', 'N'},
                                  'GWT-4': {'Pt', 'U', 'N'}, 'RPT-1': {'N'}},
}

def fmt(v, g): return v if g is None else f'{v}/{g}'

def known_answer_and_discrimination():
    rows, agree, total = [], 0, 0
    for name, fnd in SYSTEMS.items():
        ind = {k: IND[k] for k in IND if k in GWT_RPT or name.startswith('Claude')}
        v, G, _ = audit(ind, ENT, fnd)
        cells = [fmt(v[i], G[i]) for i in GWT_RPT]
        ref = REFERENCE.get(name, {})
        ok = [v[i] in ref[i] for i in ref]
        agree += sum(ok); total += len(ok)
        rows.append((name, cells, f'{sum(ok)}/{len(ok)}' if ok else '–'))
    return rows, agree, total

def sensitivity():
    base = SYSTEMS['Claude (2026)']
    scen = {
     'baseline (lenient reading)': dict(),
     'strict entailment reading': dict(rho='strict'),
     'independent evidence only (grades A, B)': dict(allowed='AB'),
     'J-space treated as training-targeted': dict(targeted=frozenset({'jspace'})),
    }
    out = {}
    v0, G0, _ = audit(IND, ENT, base)
    for name, kw in scen.items():
        v, G, _ = audit(IND, ENT, base, **kw)
        out[name] = {i: fmt(v[i], G[i]) for i in IND}
        out[name]['_changed_verdicts'] = sum(v[i] != v0[i] for i in IND)
        out[name]['_changed_grades'] = sum(G[i] != G0[i] for i in IND)
    return out

def property_tests(n=100000, seed=0):
    rnd = random.Random(seed); viol = {'consistency': 0, 'conservative': 0, 'monotone': 0, 'strict_only_demotes': 0}
    order = {'M': 3, 'Pt': 2, 'U': 1, 'N': 0}
    for t in range(n):
        k = rnd.randint(2, 7)
        names = [f'I{a}' for a in range(k)]
        ent = {}
        for a in range(k):                          # random DAG: edges only to lower indices
            js = [names[b] for b in range(a) if rnd.random() < 0.35]
            if js: ent[names[a]] = js
        inds = {nm: [f'f{x}' for x in range(rnd.randint(1, 3))] for nm in names}
        fnd = {}
        for nm, fs in inds.items():
            for f in fs:
                st = rnd.choice('PWAX??')
                fnd[(nm, f)] = (st, [(rnd.choice(GRADES), '') for _ in range(rnd.randint(1, 2))] if st != '?' else [])
        v, G, _ = audit(inds, ent, fnd)
        vs, _, _ = audit(inds, ent, fnd, rho='strict')
        for i, js in ent.items():
            for j in js:
                if v[i] == 'M' and v[j] != 'M': viol['consistency'] += 1
                if v[j] == 'N' and v[i] == 'M': viol['consistency'] += 1
                if vs[j] == 'N' and vs[i] != 'N': viol['consistency'] += 1
        for i in inds:
            if (vs[i] in ('M', 'Pt')) and v[i] not in ('M', 'Pt'): viol['strict_only_demotes'] += 1
            for f in inds[i]:          # conservativeness: grade never stronger than an asserted own feature's support
                st, items = fnd[(i, f)]
                if v[i] not in ('U', 'N') and st != '?' and G[i] and GRADES.index(G[i]) < GRADES.index(gmax([g for g, _ in items])):
                    viol['conservative'] += 1
        # monotonicity: strengthen one evidence item; no grade may get weaker, no verdict may change
        keys = [kk for kk, (st, it) in fnd.items() if it]
        if keys:
            kk = rnd.choice(keys); st, it = fnd[kk]
            g2 = GRADES[max(GRADES.index(it[0][0]) - 1, 0)]
            fnd2 = dict(fnd); fnd2[kk] = (st, [(g2, '')] + it[1:])
            v2, G2, _ = audit(inds, ent, fnd2)
            for i in inds:
                if v2[i] != v[i] or (G[i] and G2[i] and GRADES.index(G2[i]) > GRADES.index(G[i])): viol['monotone'] += 1
    return viol

if __name__ == '__main__':
    v, G, absent = audit(IND, ENT, SYSTEMS['Claude (2026)'])
    print('WORKED AUDIT (Claude 2026):')
    for i in IND: print(' ', i, fmt(v[i], G[i]), 'absent/weak:', absent[i])
    rows, a, t = known_answer_and_discrimination()
    print('\nKNOWN-ANSWER AND DISCRIMINATION:  agreement', a, '/', t)
    for r in rows: print(' ', r)
    print('\nSENSITIVITY (Claude 2026):')
    for k, s in sensitivity().items(): print(' ', k, s)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    print('\nPROPERTY TESTS on', n, 'random audits:', property_tests(n))
