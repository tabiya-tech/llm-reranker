"""Step 3: scores the arms on the 10 practice ads. No API calls."""

import collections

import common as C

rows = C.saved()
K = collections.defaultdict(dict)
E = collections.defaultdict(dict)
for r in rows:
    if 'essential' in r and r['split'] == 'practice':
        K[r['arm']][r['i']] = r['essential'] + r['optional']
        E[r['arm']][r['i']] = set(r['essential'])
D = C.docs()
s = C.settings()
K['keep_all'] = {i: [c.esco_uuid for c in C.candidates(D[i], s)] for i in C.PRACTICE}
for a, k in K.items():
    if len(k) < 10:
        print(a, 'incomplete', len(k))
        continue
    x = C.score(C.PRACTICE, k)
    print(
        f"{a:18s} P {x['precision']['value']:.3f} R {x['recall']['value']:.3f} F1 {x['f1']['value']:.3f} {[round(v, 2) for v in x['f1']['ci95']]} kept/ad {x['kept_per_ad']:.1f} essential/ad {sum(map(len, E[a].values())) / 10:.1f}"
    )
    if a != 'keep_all':
        j = [len(E[a][i] & E['flash'][i]) / (len(E[a][i] | E['flash'][i]) or 1) for i in C.PRACTICE]
        print('    essential overlap with flash %.3f' % C.np.mean(j))
