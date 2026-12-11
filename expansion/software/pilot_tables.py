"""Summarize the pilot, including native successes from incomplete protected groups."""
from common import *
set_env('ordinary')
from collections import Counter
import numpy as np
from coordinate import WORK,RECEIPTS,JOURNAL,quantities
from science import coefficients,morphology,ORDERS

def main():
    rows=[]
    for path in sorted(JOURNAL.glob('*/*.json')):
        e=read(path)
        if e['stage']!='pilot' or e['partition']=='sealed_test':continue
        if not any(v['ok'] for v in e['attempts']):continue
        r=json.loads(gzip.decompress((RECEIPTS/e['partition']/(e['group_id']+'.json.gz')).read_bytes()))
        for v in r['results']:
            if v['ok']:
                row=v['row'];_,z=coefficients(row);m=morphology(row,z)
                m['quota_included']=e['complete'];rows.append(m)
    atomic(ROOT/'reports/pilot-morphology-all-native.jsonl.gz',gzip.compress(b''.join(pack(x)+b'\n' for x in rows),mtime=0))
    stats=[];truth={}
    for star in ['primary','secondary']:
        detected=[r['native'][star] for r in rows if r['native'] is not None and r['native'][star]['detected']]
        truth[star]=dict(detected=len(detected),depth=quantities([r['depth'] for r in detected]),width_cycles=quantities([r['width_cycles'] for r in detected]),
                         phase_definition='orbital cycles modulo 1 with superior conjunction at zero; per-curve timings in morphology file')
    for k in ORDERS:
        rr=[row['orders'][str(k)] for row in rows]
        d=dict(harmonics=k,pooled_rms=float(np.sqrt(np.mean([x['rms']**2 for x in rr]))),worst_sample=max(x['max_absolute'] for x in rr),
               median_curve_rms=float(np.median([x['rms'] for x in rr])))
        for star in ('primary','secondary'):
            a=[r[star] for r in rr if star in r]
            d[star]={'missed':sum(v['missed'] for v in a),'invented':sum(v['invented'] for v in a)}
            for key in ('depth_error','width_error_cycles','timing_error_cycles'):
                d[star][key]=quantities([v[key] for v in a if v[key] is not None])
        stats.append(d)
    write(ROOT/'reports/pilot-fft-all-native.json',dict(all_nonsealed_successes=len(rows),quota_successes=sum(x['quota_included'] for x in rows),total_distinct_groups=len({x['group_id'] for x in rows}),
        supplementary_successes=sum(not x['quota_included'] for x in rows),n_unmeasurable=sum(r['native'] is None for r in rows),native_eclipses=truth,orders=stats))
    lines=['# Fourier reconstruction on the non-sealed pilot',
           '',f'All {len(rows)} successful non-sealed pilot curves are included. {sum(r["quota_included"] for r in rows)} belong to complete quota groups. Each curve uses its original 512 distinct samples and the median-normalized native flux. The orders were fixed in the sampling plan. All stored spectra retain the DC term and the full range to the Nyquist bin.',
           '','| Harmonics | Pooled RMS | Worst sample | Primary missed / invented | Secondary missed / invented |',
           '|---:|---:|---:|---:|---:|']
    for d in stats:
        p,s=d['primary'],d['secondary']
        lines.append(f"| {d['harmonics']} | {d['pooled_rms']:.7f} | {d['worst_sample']:.7f} | {p['missed']} / {p['invented']} | {s['missed']} / {s['invented']} |")
    lines+=['','RMS is pooled over equally weighted curves and samples. Worst sample is the largest absolute relative-flux error in the full non-sealed pilot. An order of 16 keeps bins 0 through 16. The series origin is stored phase −0.5.','',
        '| Harmonics | Primary depth error | Secondary depth error | Primary width error | Secondary width error | Primary timing error | Secondary timing error |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for d in stats:
        def quant(star,key):return d[star][key]['p95']
        vals=[quant(star,key) for key in ('depth_error','width_error_cycles','timing_error_cycles') for star in ('primary','secondary')]
        lines.append('| '+str(d['harmonics'])+' | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    lines+=['','The second table reports 95th-percentile absolute errors. Depth is measured in median-normalized flux. Width is full width at half depth in cycles. Timing is the phase of maximum eclipse deficit. Width and timing errors compare events detected in both curves and timing uses the shortest circular phase difference. Detection requires at least two adjacent samples with deficit ≥0.0001.',
        '',f"The native reference had {truth['primary']['detected']} detectable primary events and {truth['secondary']['detected']} detectable secondary events. The median detected depths were {truth['primary']['depth']['median']:.5f} and {truth['secondary']['depth']['median']:.5f}, with median widths of {truth['primary']['width_cycles']['median']:.5f} and {truth['secondary']['width_cycles']['median']:.5f} cycles.",
        '','Detached and semi-detached deficits use a second native only-horizon calculation with the same phases and normalization. Contact systems use the two photometric minima relative to a periodic baseline through the native quadrature maxima. Primary and secondary windows are identified by conjunction, so either eclipse can be deeper. At 512 samples, un-interpolated minimum timing has a resolution of 1/512 cycle. Per-curve records include native and reconstructed depths, widths, timings and detection flags. [Per-curve morphology](pilot-morphology-all-native.jsonl.gz) · [Full numerical statistics](pilot-fft-all-native.json)','']
    (ROOT/'reports/FFT.md').write_text('\n'.join(lines))
if __name__=='__main__':main()
