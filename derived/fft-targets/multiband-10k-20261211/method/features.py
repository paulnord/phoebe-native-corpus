"""Physical settings only. Null is accepted solely for a known inapplicable setting."""
import math


def layout():
    columns = []
    def add(path, operation, unit='1', **extras):
        suffix = {'value':'','log':'__ln','cos_deg':'__cos','indicator':'__'+str(extras.get('level','')),
                  'active':'__applicable','first':'__coefficient_1','length':'__count',
                  'ecos':'__e_cos','esin':'__e_sin','bool':''}[operation]
        columns.append(dict(name=path+suffix, source=path, transform=operation, input_unit=unit, **extras))
    def cat(path, levels, condition=None):
        for v in levels:
            args = {} if condition is None else {'when':condition}
            add(path,'indicator',level=v,levels=levels,**args)
    def num(path, unit='1', op='value', condition=None):
        args = {} if condition is None else {'when':condition}
        if condition: add(path,'active',when=condition)
        add(path,op,unit,**args)

    cat('inputs.geometry',['contact','detached','semi-detached'])
    cat('inputs.donor',['primary','secondary'], 'semi')
    cat('inputs.radius_constraint.kind',['common_envelope_fillout','two_fractional_radii',
                                         'lobe_filling_donor_plus_free_radius','lobe_filling_donor_plus_free_lobe_fraction'])
    for k,unit,op in [('period_d','d','log'),('inclination_deg','deg','cos_deg'),('eccentricity','1','value'),
                      ('omega_deg','deg','ecos'),('omega_deg','deg','esin'),('ascending_node_deg','deg','value'),
                      ('t0_supconj_d','d','value'),('mass_primary_Msun','Msun','log'),
                      ('q_M2_over_M1','1','log'),('temperature_ratio_T2_T1','1','value')]:
        num('inputs.'+k,unit,op)
    for k,cond in [('fillout_factor','contact'),('free_lobe_fraction','free_lobe'),
                   ('primary_requiv_over_a','free_radius_primary'),('secondary_requiv_over_a','free_radius_secondary')]:
        num('inputs.radius_constraint.'+k, condition=cond)
    for k,unit in [('mass_secondary_Msun','Msun'),('semi_major_axis_Rsun','Rsun'),
                   ('primary_requiv_over_a','1'),('secondary_requiv_over_a','1'),
                   ('primary_requiv_Rsun','Rsun'),('secondary_requiv_Rsun','Rsun')]:
        num('derived.'+k,unit)
    num('derived.common_envelope_potential',condition='contact')
    num('inputs.envelope_abundance_dex','dex',condition='contact')
    cat('inputs.irradiation_method',['horvat','none'])
    add('inputs.irradiation_enabled','bool')
    cat('inputs.third_light_mode',['flux'])
    num('inputs.third_light_W_m2','W m^-2')
    add('inputs.spots','length','spots')
    for star in ['primary','secondary']:
        p='inputs.'+star+'.'
        cat(p+'atmosphere',['blackbody','ck2004','tmap_sdO'] if star=='primary' else ['ck2004'])
        num(p+'teff_K','K','log')
        num(p+'abundance_dex','dex',condition=star+'_ck')
        if star=='primary': num(p+'log10_He_H_by_number','dex',condition=star+'_tmap')
        cat(p+'surface',['roche','sphere'])
        for k,unit in [('spin_orbit_frequency_ratio','1'),('spin_pitch_deg','deg'),('spin_yaw_deg','deg'),
                       ('gravity_darkening_bol','1'),('irradiation_reflection_fraction_bol','1')]:
            num(p+k,unit)
        ld=p+'limb_darkening.'
        cat(ld+'mode',['interp','manual'] if star=='primary' else ['interp'])
        if star=='primary':
            cat(ld+'law',['linear'],'primary_manual')
            num(ld+'coefficients',op='first',condition='primary_manual')
        cat(ld+'bolometric_mode',['lookup'])
        cat(ld+'bolometric_law',['logarithmic'])
        cat(ld+'bolometric_coefficient_source',['auto'])
    for k,levels in [('passband',['Johnson:V']),('exposure_integration',['none']),
                     ('phase_zero',['t0_supconj']),('phase_period',['period']),('intensity_weighting',['energy']),
                     ('pblum_mode',['component-coupled']),('mesh_method',['marching']),('horizon_method',['boolean']),
                     ('eclipse_method',['native']),('dynamics',['keplerian'])]:
        cat('observation.'+k,levels)
    for k,unit in [('exposure_s','s'),('exposure_oversample_configured','samples'),('primary_pblum_W','W'),
                   ('distance_m','m'),('Av_mag','mag'),('Rv','1'),('atmosphere_extrapolation_max_fraction','1')]:
        num('observation.'+k,unit)
    num('observation.triangles_per_star','triangles',condition='separate_surfaces')
    num('observation.triangles_common_envelope','triangles',condition='contact')
    add('observation.ltte','bool')
    return columns


def encode(row, columns):
    i = row['inputs']
    g = i['geometry']
    radius = i['radius_constraint']['kind']
    free_lobe = radius=='lobe_filling_donor_plus_free_lobe_fraction'
    active = {'contact':g=='contact','semi':g=='semi-detached','free_lobe':free_lobe,'separate_surfaces':g!='contact'}
    for star in ('primary','secondary'):
        active['free_radius_'+star] = g=='detached' or (g=='semi-detached' and not free_lobe and i['donor']!=star)
        active[star+'_ck'] = i[star]['atmosphere']=='ck2004'
        active[star+'_tmap'] = i[star]['atmosphere']=='tmap_sdO'
        active[star+'_manual'] = i[star]['limb_darkening']['mode']=='manual'
        if i[star]['limb_darkening']['passband_coefficient_source'] is not None:
            raise ValueError('Unsupported active passband lookup source')
    secondary = i['secondary']
    if (secondary['log10_He_H_by_number'] is not None or secondary['limb_darkening']['law'] is not None
            or secondary['limb_darkening']['coefficients'] is not None or i['spots']!=[]):
        raise ValueError('Unexpected secondary atmosphere, limb darkening or spot settings')
    if row['unknown'] or row['observation']['phase_zero']!='t0_supconj':
        raise ValueError('Unresolved evidence or phase convention')
    values = []
    for col in columns:
        value = row
        for key in col['source'].split('.'):
            value=value[key]
        op=col['transform']
        applies = active[col['when']] if 'when' in col else True
        if applies == (value is None):
            raise ValueError('Missing active value or unexpected inactive value: '+col['source'])
        if op=='active': x=int(applies)
        elif not applies: x=0.0
        elif op=='indicator':
            if value not in col['levels']: raise ValueError('Unexpected category at '+col['source'])
            x=int(value==col['level'])
        elif op=='bool':
            if type(value) is not bool: raise ValueError(col['source'])
            x=int(value)
        elif op=='length': x=len(value)
        elif op=='first':
            if len(value)!=1: raise ValueError('Expected manual linear limb darkening')
            x=value[0]
        elif op=='log': x=math.log(value)
        elif op=='cos_deg': x=math.cos(math.radians(value))
        elif op=='ecos': x=i['eccentricity']*math.cos(math.radians(value))
        elif op=='esin': x=i['eccentricity']*math.sin(math.radians(value))
        else: x=value
        if not isinstance(x,(float,int)) or not math.isfinite(x): raise ValueError(col['source'])
        values.append(x)
    return values
