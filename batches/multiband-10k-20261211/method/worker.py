"""Compute one frozen physical group using the pinned corpus engines."""
from common import *
import copy,fcntl,platform,resource,sys,time
from native_inputs import physical_inputs

def stamp(path):
    stat=Path(path).stat()
    return dict(path=str(Path(path).resolve()),bytes=stat.st_size,mtime_ns=stat.st_mtime_ns,inode=stat.st_ino)
def backend(regime,deep=False):
    set_env(regime)
    import numpy as np,phoebe,libphoebe
    assert phoebe.__version__=='2.5.4'
    sys.path.insert(0,str(ROOT/'software/pinned'))
    if regime=='hot':import hot as engine
    else:
        import ordinary as engine,native_planck
        assert filehash(native_planck.__file__)=='0012f9b7a186c74533e0b83af039a71a566b8b2de864692601a79ee276def26d'
        native_planck.install_low_temperature_planck()
        phoebe.interactive_checks_off();phoebe.interactive_constraints_on()
    assert filehash(engine.__file__)==DRIVERS[regime]
    phoebe.multiprocessing_off()
    d=phoebe.list_installed_passbands(full_dict=True)
    proof=ROOT/'environment'/f'{regime}.json'
    previous={} if deep else read(proof)['tables']
    tables={}
    for band in BANDS:
        entry=stamp(d[band]['fname'])
        if deep:entry['sha256']=filehash(entry['path'])
        else:
            older=previous[band]
            if any(older[k]!=v for k,v in entry.items()):raise RuntimeError('Table file changed since host parity '+band)
            entry['sha256']=older['sha256']
        if entry['sha256']!=HASHES[regime][band]:raise RuntimeError('Unexpected table '+band)
        tables[band]=entry
    evidence=dict(host=platform.node().split('.')[0],regime=regime,python=platform.python_version(),numpy=np.__version__,
                  phoebe=phoebe.__version__,native_extension_sha256=filehash(libphoebe.__file__),tables=tables,
                  driver_sha256=DRIVERS[regime],driver_commit=COMMITS[regime],planck_patch=(regime=='ordinary'),
                  threads={k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')})
    evidence['numerical_profile']={'OPENBLAS_CORETYPE':os.environ.get('OPENBLAS_CORETYPE'),'NPY_DISABLE_CPU_FEATURES':os.environ.get('NPY_DISABLE_CPU_FEATURES')}
    if deep:write(proof,evidence)
    return np,engine,evidence

def original_settings(binary):
    fields=('mesh_method','mesh_offset','mesh_init_phi','ntriangles','distortion_method','eclipse_method','horizon_method',
        'dynamics_method','ltte','irrad_method','fti_method','fti_oversample','extrapolation_max_frac','atm_extrapolation_method',
        'ld_extrapolation_method','blending_method','atm','ld_mode','ld_func','ld_coeffs','ld_coeffs_source','ld_mode_bol',
        'ld_func_bol','ld_coeffs_bol','ld_coeffs_source_bol','abun','loghefrac','gravb_bol','syncpar','pitch','yaw',
        'irrad_frac_refl_bol','irrad_frac_lost_bol','l3','l3_mode','exptime','intens_weighting','phases_t0','phases_period',
        'phases_dpdt','dperdt','dpdt','long_an','pblum','pblum_mode','Rv','Av','distance','vgamma')
    params=binary.filter(qualifier=list(fields),context=['component','compute','dataset','system'],check_visible=False,check_default=False)
    vals={}
    for prm in params.to_list():
        if prm.component=='_default' or prm.dataset=='_default':continue
        value=prm.get_value()
        vals[prm.twig]=dict(value=value.tolist() if hasattr(value,'tolist') else value,unit=str(getattr(prm,'default_unit','')))
    return vals

def member(group,variant,stage,engine,np,templates):
    p=variant['parameters'];name=group['regime'];mode=group['mode']
    x=np.arange(512,dtype='float64')/512-.5
    with physical_inputs(p, mode):
        if name=='hot':
            px,raw=engine._hot_primary_flux(p,'refined',phases=x,ntriangles=group['mesh'])
            binary=engine._hot_bundles[p['hot_atmosphere']]
        else:
            px,raw=engine._physical_flux(p,'preview',phases=x,ntriangles=group['mesh'],_retry_invalid=False)
            binary=engine._contact_bundle if mode=='contact' else engine._semi_bundles[p['donor']] if mode.startswith('semi') else engine._bundle
    if not np.array_equal(px,x) or raw.shape!=(512,) or not np.all(np.isfinite(raw)&(raw>0)):raise ValueError('Invalid phase grid or nonfinite native flux')
    def val(q,c):return binary.get_value(q,component=c,context='component',check_visible=False)
    diag=original_settings(binary)
    t=copy.deepcopy(templates[p.get('hot_atmosphere',mode)])
    inputs,derived,obs=t['inputs'],t['derived'],t['observation']
    inputs.update(period_d=val('period','binary'),inclination_deg=val('incl','binary'),eccentricity=val('ecc','binary'),omega_deg=val('per0','binary'),
                  mass_primary_Msun=val('mass','primary'),q_M2_over_M1=val('q','binary'),temperature_ratio_T2_T1=p['temperature_ratio'],
                  t0_supconj_d=val('t0_supconj','binary'),ascending_node_deg=val('long_an','binary'),
                  irradiation_enabled=p['irradiation'],irradiation_method=binary.get_value('irrad_method',context='compute'))
    if mode=='contact':
        inputs['envelope_abundance_dex']=val('abun','contact_envelope')
    obs['horizon_method']=binary.get_value('horizon_method',context='compute')
    if binary.features:raise ValueError('Unexpected surface feature')
    sma=val('sma','binary')
    for star in ('primary','secondary'):
        s=inputs[star];r=val('requiv',star);derived[star+'_requiv_Rsun']=r;derived[star+'_requiv_over_a']=r/sma
        s.update(teff_K=val('teff',star),atmosphere=binary.get_value('atm',component=star,context='compute'),
                 spin_orbit_frequency_ratio=val('syncpar',star),spin_pitch_deg=val('pitch',star),spin_yaw_deg=val('yaw',star),
                 gravity_darkening_bol=val('gravb_bol',star),irradiation_reflection_fraction_bol=val('irrad_frac_refl_bol',star))
        s['surface']='roche' if mode!='detached' else binary.get_value('distortion_method',component=star,context='compute')
        if s['atmosphere']=='tmap_sdO':s['log10_He_H_by_number']=val('loghefrac',star)
        if s['atmosphere']=='ck2004':s['abundance_dex']=val('abun','contact_envelope' if mode=='contact' else star)
        ld=s['limb_darkening']
        ld['mode']=binary.get_value('ld_mode',component=star,dataset='observed_lc')
        ld['law']=binary.get_value('ld_func',component=star,dataset='observed_lc',check_visible=False) if ld['mode']!='interp' else None
        ld['coefficients']=list(binary.get_value('ld_coeffs',component=star,dataset='observed_lc',check_visible=False)) if ld['mode']=='manual' else None
        ld['passband_coefficient_source']=binary.get_value('ld_coeffs_source',component=star,dataset='observed_lc',check_visible=False) if ld['mode']=='lookup' else None
        ld['bolometric_coefficient_source']=binary.get_value('ld_coeffs_source_bol',component=star,check_visible=False)
    req=dict(kind=None,fillout_factor=None,free_lobe_fraction=None,primary_requiv_over_a=None,secondary_requiv_over_a=None)
    derived.update(mass_secondary_Msun=val('mass','secondary'),semi_major_axis_Rsun=sma,radius_provenance='native PHOEBE bundle after constraints',common_envelope_potential=None)
    if mode=='contact':
        req.update(kind='common_envelope_fillout',fillout_factor=val('fillout_factor','contact_envelope'))
        derived['common_envelope_potential']=val('pot','contact_envelope')
    elif mode.startswith('semi'):
        free='secondary' if p['donor']=='primary' else 'primary'
        actual=val('requiv',free)/val('requiv_max',free)
        if abs(actual-group['free_lobe_fraction'])>2e-8:raise RuntimeError('Native free-star Roche fraction mismatch')
        req.update(kind='lobe_filling_donor_plus_free_lobe_fraction',free_lobe_fraction=group['free_lobe_fraction'])
    else:
        req.update(kind='two_fractional_radii',primary_requiv_over_a=p['radius_primary'],secondary_requiv_over_a=p['radius_secondary'])
    inputs['radius_constraint']=req
    obs.update(flux_normalization='median_all',triangles_per_star=None if mode=='contact' else group['mesh'],triangles_common_envelope=group['mesh'] if mode=='contact' else None)
    norm=float(np.median(raw));relative=raw/norm
    digest=lambda arr:sha(np.asarray(arr,dtype='<f8').tobytes())
    row=dict(curve_id=sha(('native-batch-1.2.0/'+variant['id']).encode()),source='expansion-'+name,source_id=variant['id'],inputs=inputs,derived=derived,
        observation=obs,phase=x.tolist(),flux=relative.tolist(),flux_native_W_m2=raw.tolist(),normalization_native_W_m2=norm,
        phase_sha256=digest(x),flux_sha256=digest(relative),native_flux_sha256=digest(raw),metadata_ref=name,
        factory_settings_ref='expansion/metadata/defaults-'+mode+'.json',unknown=[],replay_ready=True,fft_grid_ready=True,fft_ready=True,
        fft_training_ready=group['partition']=='train',
        phase_grid=dict(n_samples=512,n_distinct_coordinate_values=512,distinct_orbital_phases=512,repeated_orbital_endpoint=False,
                        endpoint_abs_flux_difference=None,full_uniform_cycle=True,uniform=True,step_cycles=1/512,phase_min=-.5,phase_max=511/512-.5,origin='arange(512)/512 - 0.5'),
        split=dict(original=group['partition'],source_group=group['group_id'],group_id=group['group_id'],partition=group['partition'],
                   training_allowed=group['partition']=='train',sealed=group['partition']=='sealed_test',group_crosses_original_splits=False,
                   group_crosses_original_roles=False,cross_partition_lineage=False),
        region=group['region'],stratum=group['stratum'],variant=variant.get('variant','reference'),pilot=stage=='pilot',
        neighborhood_id=group.get('neighborhood_id'),proposed_projected_separation_ratio=variant.get('proposed_projected_separation_ratio'),
        native_settings=diag,driver_parameters=p,host=platform.node().split('.')[0],physics_commit=COMMITS[name],physics_sha256=DRIVERS[name],
        table_sha256=HASHES[name],phoebe_version='2.5.4',native_features=[],numerical_profile={'OPENBLAS_CORETYPE':os.environ.get('OPENBLAS_CORETYPE'),'NPY_DISABLE_CPU_FEATURES':os.environ.get('NPY_DISABLE_CPU_FEATURES')})
    if (stage=='pilot' and group['partition'] not in ('sealed_test','parity') and mode!='contact') or group['region']=='eccentric-grazing':
        try:
            binary.set_value('eclipse_method',context='compute',value='only_horizon')
            binary.run_compute(model='continuum',overwrite=True,progressbar=False)
            continuum=np.asarray(binary.get_value('fluxes',dataset='observed_lc',model='continuum'))/norm
            if continuum.shape!=(512,) or not np.all(np.isfinite(continuum)&(continuum>0)):raise ValueError('Invalid native continuum')
            row['native_auxiliary']={'horizon':continuum.tolist(),'phase_sha256':digest(x),'horizon_sha256':digest(continuum)}
        except Exception as err:row['native_auxiliary']={'horizon_error':str(err)[:1000]}
        finally:binary.set_value('eclipse_method',context='compute',value='native')
    return row
def reason(err):
    s=str(err.__cause__ or err).lower()
    if any(k in s for k in ('extrapolation','atmosphere table','out of bounds','specific intensit','out-of-bound')):return 'atmosphere coverage'
    if any(k in s for k in ('overflow','roche','l1','critical radius','critical potential')):return 'Roche geometry'
    if any(k in s for k in ('mesh','triang','projection','rough','surface element','triangulation','marching')):return 'surface mesh'
    if any(k in s for k in ('nonfinite','finite','invalid flux')):return 'invalid native flux'
    return 'native constraint or compute refusal'

def usability(group,members):
    if any(not m['ok'] for m in members):
        return False,dict(reason='native or infrastructure failure')
    if group['region']!='eccentric-grazing':
        return True,dict(reason='complete native group')
    from science import morphology
    events={m['row']['variant']:morphology(m['row'],None,False)['native'] for m in members}
    limiting=group['sampling_details']['limiting_event']
    other='secondary' if limiting=='primary' else 'primary'
    if any(v is None for v in events.values()):
        return False,dict(reason='native horizon unavailable',events=events,limiting_event=limiting)
    usable=(events['inside'][limiting]['detected'] and events['inside'][other]['detected']
            and not events['outside'][limiting]['detected'] and events['outside'][other]['detected'])
    return bool(usable),dict(reason='verified eclipse disappearance' if usable else 'native eclipse criterion',events=events,limiting_event=limiting)

def compute(job):
    g,stage=job['group'],job['stage'];plan=job['plan_hash']
    path=ROOT/'checkpoints'/g['partition']/g['group_id']
    path.mkdir(parents=True,exist_ok=True)
    with (path/'lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        key=sha(pack(job));done=path/'group.json.gz'
        if done.exists():
            saved=json.loads(gzip.decompress(done.read_bytes()))
            if saved['job_sha256']!=key:raise RuntimeError('Checkpoint belongs to another plan or stage')
            return saved
        np,engine,evidence=backend(g['regime']);templates=read(ROOT/'metadata/templates.json');members=[]
        for v in g['members']:
            mp=path/(v['id']+'.json.gz')
            if mp.exists():
                result=json.loads(gzip.decompress(mp.read_bytes()));assert result['job_sha256']==key
            else:
                start=time.time()
                write(path/'active.json',dict(id=v['id'],started_unix=start,job_sha256=key))
                try:
                    row=member(g,v,stage,engine,np,templates)
                    result=dict(ok=True,row=row)
                except (ValueError,RuntimeError) as err:
                    # Integrity/adapter problems are operational faults, never design refusals.
                    if 'Roche fraction mismatch' in str(err) or 'Unexpected surface feature' in str(err) or 'adapter:' in str(err):raise
                    result=dict(ok=False,reason=reason(err),error=str(err)[:1600],cause=str(err.__cause__)[:900] if err.__cause__ else None,
                                parameters=v['parameters'],variant=v.get('variant'),mode=g['mode'],mesh=g['mesh'])
                    if g['regime']=='ordinary':engine._reset_curve_bundle(v['parameters'])
                    elif hasattr(engine,'_hot_bundles'):engine._hot_bundles.pop(v['parameters'].get('hot_atmosphere'),None)
                result.update(id=v['id'],group_id=g['group_id'],stratum=g['stratum'],region=g['region'],partition=g['partition'],stage=stage,
                              started_unix=start,seconds=time.time()-start,max_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                              host=evidence['host'],job_sha256=key,plan_sha256=plan,metadata_ref=g['regime'])
                atomic(mp,gzip.compress(pack(result),compresslevel=2,mtime=0))
            members.append(result)
        complete,quality=usability(g,members)
        saved=dict(job_sha256=key,plan_sha256=plan,stage=stage,group_id=g['group_id'],host=evidence['host'],
                   results=members,results_sha256=sha(pack(members)),native_complete=all(m['ok'] for m in members),
                   complete=complete,quality=quality)
        atomic(done,gzip.compress(pack(saved),compresslevel=2,mtime=0));return saved
if __name__=='__main__':
    if sys.argv[1]=='preflight':
        _,_,proof=backend(sys.argv[2],deep=True);print(json.dumps(proof))
    else:
        job=json.load(sys.stdin)
        result=compute(job);sys.stdout.buffer.write(pack(result)+b'\n')
