"""Replay one corpus row on its stored phases with its exact passband files.

Usage: python run.py selected-row.json source-metadata.json > comparison.json
Set PHOEBE_PBDIR before invocation when using the extended hot tables.
"""
import hashlib
import json
import os
import platform
from pathlib import Path
import sys

os.environ.update(PHOEBE_ENABLE_MPI='FALSE', PHOEBE_ENABLE_ONLINE_PASSBANDS='FALSE',
                  PHOEBE_ENABLE_PLOTTING='FALSE', PHOEBE_MULTIPROC_NPROCS='0',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
import numpy as np
import phoebe

def replay(row, metadata):
    spec = metadata[row['metadata_ref']]
    if not row['replay_ready'] or phoebe.__version__ != spec['phoebe_version']:
        raise ValueError('Incomplete provenance or incompatible PHOEBE version')
    actual = {}
    for band, expected in spec['table_sha256'].items():
        path = Path(phoebe.list_installed_passbands(full_dict=True)[band]['fname'])
        actual[band] = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual[band] != expected:
            raise ValueError(f'Table hash mismatch for {band}')
    if spec['planck_patch']:
        sys.path.insert(0, str(Path(__file__).resolve().parent / 'upstream'))
        import native_planck
        if hashlib.sha256(Path(native_planck.__file__).read_bytes()).hexdigest() != '0012f9b7a186c74533e0b83af039a71a566b8b2de864692601a79ee276def26d':
            raise ValueError('Ordinary native patch hash mismatch')
        native_planck.install_low_temperature_planck()
    phoebe.multiprocessing_off()
    p, s = row['inputs'], row['observation']
    phase = np.asarray(row['phase'])
    kind, donor = p['geometry'], p['donor']
    binary = phoebe.default_contact_binary() if kind == 'contact' else (
        phoebe.default_binary(semidetached=donor) if donor else phoebe.default_binary())
    def orb(q,v): binary.set_value(q,component='binary',context='component',value=v)
    def star(q,c,v): binary.set_value(q,component=c,context='component',value=v)
    def dataset(q,v,**kw): binary.set_value(q,dataset='observed_lc',context='dataset',value=v,**kw)
    binary.flip_constraint('mass@primary',solve_for='sma@binary')
    if kind == 'contact':
        binary.flip_constraint('pot@contact_envelope',solve_for='requiv@primary')
        binary.flip_constraint('fillout_factor@contact_envelope',solve_for='pot@contact_envelope')
    binary.add_dataset('lc',dataset='observed_lc',passband=s['passband'],compute_phases=phase)
    orb('period',p['period_d'])
    star('mass','primary',p['mass_primary_Msun'])
    orb('q',p['q_M2_over_M1'])
    orb('incl',p['inclination_deg'])
    if kind=='detached':
        orb('ecc',p['eccentricity'])
        orb('per0',p['omega_deg'])
    req = p['radius_constraint']
    if kind=='contact':
        star('fillout_factor','contact_envelope',req['fillout_factor'])
        star('abun','contact_envelope',p['envelope_abundance_dex'])
    else:
        sma=binary.get_value('sma',component='binary',context='component')
        for cn in ('primary','secondary'):
            if cn==donor: continue
            if req['free_lobe_fraction'] is not None:
                r=req['free_lobe_fraction']*binary.get_value('requiv_max',component=cn,context='component')
            else:
                r=req[cn+'_requiv_over_a']*sma
            star('requiv',cn,r)
    for cn in ('primary','secondary'):
        comp=p[cn]
        binary.set_value('atm',component=cn,context='compute',value=comp['atmosphere'])
        star('teff',cn,comp['teff_K'])
        if comp['log10_He_H_by_number'] is not None: star('loghefrac',cn,comp['log10_He_H_by_number'])
        if kind!='contact' and comp['abundance_dex'] is not None: star('abun',cn,comp['abundance_dex'])
        star('gravb_bol',cn,comp['gravity_darkening_bol'])
        star('irrad_frac_refl_bol',cn,comp['irradiation_reflection_fraction_bol'])
        ld=comp['limb_darkening']
        dataset('ld_mode',ld['mode'],component=cn)
        if ld['mode']=='manual':
            dataset('ld_func',ld['law'],component=cn)
            dataset('ld_coeffs',ld['coefficients'],component=cn)
        if kind=='detached':
            binary.set_value('distortion_method',component=cn,value=comp['surface'])
    # Verify factory settings that are fixed or constrained, including synchronized contact spins.
    for cn in ('primary','secondary'):
        comp=p[cn]
        for q,k in [('syncpar','spin_orbit_frequency_ratio'),('pitch','spin_pitch_deg'),('yaw','spin_yaw_deg')]:
            assert binary.get_value(q,component=cn,context='component',check_visible=False)==comp[k]
        ld=comp['limb_darkening']
        assert binary.get_value('ld_mode_bol',component=cn)==ld['bolometric_mode']
        assert binary.get_value('ld_func_bol',component=cn,check_visible=False)==ld['bolometric_law']
    assert not binary.features and p['spots']==[]
    assert binary.get_value('t0_supconj',component='binary',context='component')==p['t0_supconj_d']
    assert binary.get_value('phases_t0',dataset='observed_lc',component='binary')==s['phase_zero']
    dataset('l3_mode',p['third_light_mode'])
    dataset('l3',p['third_light_W_m2'])
    dataset('exptime',s['exposure_s'])
    dataset('intens_weighting',s['intensity_weighting'])
    binary.set_value('fti_method',context='compute',dataset='observed_lc',value=s['exposure_integration'])
    binary.set_value('irrad_method',context='compute',value=p['irradiation_method'])
    binary.set_value_all('ntriangles',value=s['triangles_common_envelope'] or s['triangles_per_star'])
    binary.set_value_all('extrapolation_max_frac',value=s['atmosphere_extrapolation_max_fraction'])
    binary.run_compute(model='audit',progressbar=False)
    flux=np.asarray(binary.get_value('fluxes',model='audit',dataset='observed_lc'))
    rule=s['flux_normalization']
    if rule=='median_excluding_last':
        flux=flux/np.median(flux[:-1])
    elif rule=='median_only_horizon_global_49':
        binary.set_value('eclipse_method', context='compute', value='only_horizon')
        binary.run_compute(model='continuum', progressbar=False)
        horizon=np.asarray(binary.get_value('fluxes',model='continuum',dataset='observed_lc'))
        global_phase=np.round(np.linspace(-.5,.5,49),12)
        indices=np.searchsorted(phase,global_phase)
        if not np.array_equal(phase[indices],global_phase):
            raise ValueError('Stored grid lacks the archived 49 global phases')
        flux=flux/np.median(horizon[indices])
    elif rule=='median_all_times_archived_scale':
        flux=(flux/np.median(flux))*row['native_auxiliary']['flux_multiplier']
    elif rule in ('median_all','median_all_round_9'):
        flux=flux/np.median(flux)
        if rule=='median_all_round_9': flux=np.round(flux,9)
    else: raise ValueError('Unimplemented replay normalization '+str(rule))
    original=np.asarray(row['flux'])
    difference=flux-original
    return dict(curve_id=row['curve_id'],source=row['source'],source_id=row['source_id'],
        geometry=kind,donor=donor,atmospheres=[p[k]['atmosphere'] for k in ('primary','secondary')],
        passband=s['passband'],n_samples=len(flux),host=platform.node(),
        python=platform.python_version(),phoebe=phoebe.__version__,numpy=np.__version__,
        hashes=actual,rms=float(np.sqrt(np.mean(difference**2))),
        max_absolute=float(np.max(abs(difference))),exact=bool(np.array_equal(flux,original)),
        original_flux_sha256=row['flux_sha256'],replay_flux_sha256=hashlib.sha256(flux.astype('<f8').tobytes()).hexdigest())
if __name__=='__main__':
    with open(sys.argv[1]) as f: row=json.load(f)
    with open(sys.argv[2]) as f: meta=json.load(f)
    print(json.dumps(replay(row,meta),allow_nan=False))
