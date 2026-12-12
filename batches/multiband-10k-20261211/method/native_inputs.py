"""Apply sampled radiative and aligned-spin inputs to the prepared native bundle."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def physical_inputs(parameters, mode):
    values = parameters.get('native_physical_inputs')
    if values is None:
        yield
        return
    from phoebe.frontend.bundle import Bundle
    original = Bundle.run_compute
    applied = []

    def compute(bundle, *args, **kwargs):
        if kwargs.get('model') != 'ui_model' or applied:
            raise RuntimeError('adapter: unexpected native compute call')
        applied.append(True)
        if mode == 'contact':
            bundle.set_value('abun', component='contact_envelope', context='component', value=values['metallicity_dex'])
        for component in ('primary', 'secondary'):
            settings = values[component]
            def set_component(key, val):
                bundle.set_value(key, component=component, context='component', value=val)
            if mode != 'contact' and (component == 'secondary' or not parameters.get('hot_atmosphere')):
                set_component('abun', values['metallicity_dex'])
            if mode == 'detached' or (mode.startswith('semi') and component != parameters['donor']):
                set_component('syncpar', settings['spin_ratio'])
            set_component('gravb_bol', settings['gravity_darkening'])
            set_component('irrad_frac_refl_bol', settings['reflection_fraction'])
        if parameters.get('hot_atmosphere') == 'blackbody':
            bundle.set_value('ld_coeffs', component='primary', context='dataset', dataset='observed_lc',
                             value=[values['blackbody_linear_ld']])
        return original(bundle, *args, **kwargs)

    with patch.object(Bundle, 'run_compute', compute):
        yield
    if len(applied) != 1:
        raise RuntimeError('adapter: sampled inputs did not reach native compute')
