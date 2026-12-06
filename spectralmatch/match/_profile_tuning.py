"""Bounded search over profile sampling, fitting, and application settings."""

import math
from numbers import Real

import numpy as np

from ._profile_auto import partition_overlap_sites, select_profile
from ._profile_model import STRENGTH_NAMES, fit_profiles
from .native_window_sampling import parse_sample_window_size


OPTION_DEFAULTS = dict(
    validation_fraction=.25, validation_block_size=600., validation_guard=20.,
    max_validation_samples=18000, seed=3163, max_candidates=12, strength_steps=5,
    sample_window_sizes=('10crs', '1px', '3crs', '15crs'),
    grid_spacings=(500., 250., 1000.), window_radii=(750., 500., 1200.),
    identity_weights=(.01, .0025, .05), report_path=None,
)
OPTION_NAMES = dict(sample_window_size='sample_window_sizes', grid_spacing='grid_spacings',
                    window_radius='window_radii', identity_weight='identity_weights')


def parse_strength(value, name):
    if isinstance(value, str):
        if value == 'auto':
            return value
        if value.endswith('%'):
            try:
                value = float(value[:-1]) / 100
            except ValueError:
                pass
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name} must be a fraction in [0, 1], a percentage string, or auto')
    return float(value)


def _distance(value, name, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
            or value < 0 or (value == 0 and not allow_zero)):
        raise ValueError(f'{name} must be finite and {"nonnegative" if allow_zero else "positive"}')
    return float(value)


def _parameter(value, name):
    if name == 'sample_window_size':
        parse_sample_window_size(value)
        return value
    return _distance(value, name, allow_zero=(name == 'identity_weight'))


def configure_tuning(parameters, controls, auto_options):
    """Validate fixed and automatic options and list the widths to read."""
    parameters = {name: value if value == 'auto' else _parameter(value, name)
                  for name, value in parameters.items()}
    controls = {name: parse_strength(controls[name], name) for name in STRENGTH_NAMES}
    automatic = 'auto' in (*parameters.values(), *controls.values())
    if not automatic:
        if auto_options is not None:
            raise ValueError('auto_options requires at least one profile setting set to auto')
        return parameters, controls, None, (parameters['sample_window_size'],)
    if auto_options is not None and not isinstance(auto_options, dict):
        raise ValueError('auto_options must be a mapping')
    options = dict(OPTION_DEFAULTS)
    if auto_options:
        unknown = auto_options.keys() - options.keys()
        if unknown:
            raise ValueError(f'Unknown auto_options: {", ".join(sorted(unknown))}')
        options.update(auto_options)
    options['validation_fraction'] = _distance(options['validation_fraction'], 'validation_fraction')
    if options['validation_fraction'] >= 1:
        raise ValueError('validation_fraction must be below 1')
    for name in ('validation_block_size', 'validation_guard'):
        options[name] = _distance(options[name], name, allow_zero=(name == 'validation_guard'))
    for name, minimum in (('max_candidates', 1), ('strength_steps', 2), ('seed', 0),
                          ('max_validation_samples', 1)):
        if name == 'max_validation_samples' and options[name] is None:
            continue
        if type(options[name]) is not int or options[name] < minimum:
            raise ValueError(f'auto_options.{name} must be an integer >= {minimum}')
    if options['report_path'] is not None and not isinstance(options['report_path'], str):
        raise ValueError('auto_options.report_path must be a path string or null')
    for parameter, name in OPTION_NAMES.items():
        choices = options[name]
        if not isinstance(choices, (tuple, list)) or not choices:
            raise ValueError(f'auto_options.{name} must be a nonempty list')
        options[name] = tuple(dict.fromkeys(_parameter(value, parameter) for value in choices))
    widths = (options['sample_window_sizes'] if parameters['sample_window_size'] == 'auto'
              else (parameters['sample_window_size'],))
    return parameters, controls, options, tuple(dict.fromkeys((*widths, '1px')))


def fit_selected_profiles(overlaps_by_window, scene_count, *, parameters, controls, options,
                          tuning_split=None, **fit_settings):
    """Fit the specified profile or tune on native validation sites before refitting."""
    def fit(config, pairs, cache=None):
        return fit_profiles(
            pairs, scene_count, grid_spacing=config['grid_spacing'], window_radius=config['window_radius'],
            identity_weight=config['identity_weight'], scene_cache=cache, **fit_settings,
        )

    if options is None:
        scene, models, fit_report = fit(parameters, overlaps_by_window[parameters['sample_window_size']])
        return scene, {i: model.with_strengths(controls) for i, model in models.items()}, dict(
            parameters=parameters, strengths=controls, fit=fit_report,
        )

    native = [dict(pair, row_index=np.arange(len(pair['xy']))) for pair in overlaps_by_window['1px']]
    if not native:
        return {}, {}, dict(parameters=parameters, strengths=controls, fit=dict(per_pair=[], per_scene=[]),
                            tuning=dict(status='no_candidate_overlaps'))
    if tuning_split is None:
        tuning_split = partition_overlap_sites(
            native, fraction=options['validation_fraction'], block_size=options['validation_block_size'],
            guard=options['validation_guard'], max_samples=options['max_validation_samples'], seed=options['seed'],
        )
    training, validation, split = tuning_split
    if not training or not validation:
        raise ValueError('Auto tuning needs independent training and validation sites. Review the validation block size and guard.')
    train_rows = {(pair['i'], pair['j']): pair['row_index'] for pair in training}
    pilot = {}
    for width, pairs in overlaps_by_window.items():
        pilot[width] = [
            dict(i=pair['i'], j=pair['j'], xy=pair['xy'][rows],
                 raw_left=pair['raw_left'][rows], raw_right=pair['raw_right'][rows])
            for pair in pairs if (rows := train_rows.get((pair['i'], pair['j']))) is not None and len(rows) >= 2
        ]

    choices = {name: (options[OPTION_NAMES[name]] if value == 'auto' else (value,))
               for name, value in parameters.items()}
    base = {name: values[0] for name, values in choices.items()}
    trials, caches, seen = [], {}, set()

    def evaluate(config):
        signature = tuple(config.items())
        if signature in seen or len(trials) >= options['max_candidates']:
            return
        seen.add(signature)
        width = config['sample_window_size']
        cache = caches.setdefault((width, config['identity_weight']), {})
        _, models, fit_report = fit(config, pilot[width], cache)
        label, _, strengths, result = select_profile(
            [(config, models, fit_report)], validation, controls=controls,
            strength_steps=options['strength_steps'], seed=options['seed'],
        )
        trials.append(dict(parameters=label, strengths=strengths, validation_mae_dn=result['selected_mae_dn'],
                           report=result))

    for width in choices['sample_window_size']:
        evaluate(dict(base, sample_window_size=width))
    by_width = sorted(trials, key=lambda row: row['validation_mae_dn'])
    center = by_width[0]['parameters']
    for name in ('grid_spacing', 'window_radius', 'identity_weight'):
        for value in choices[name]:
            evaluate(dict(center, **{name: value}))
    best_combo = center.copy()
    for name in ('grid_spacing', 'window_radius', 'identity_weight'):
        matching = [row for row in trials if all(row['parameters'][key] == value
                    for key, value in center.items() if key != name)]
        best_combo[name] = min(matching, key=lambda row: row['validation_mae_dn'])['parameters'][name]
    evaluate(best_combo)
    if len(by_width) > 1:
        evaluate(dict(best_combo, sample_window_size=by_width[1]['parameters']['sample_window_size']))
    winner = min(trials, key=lambda row: row['validation_mae_dn'])
    config, strengths = winner['parameters'], winner['strengths']
    # Once selected, fit the chosen structure on every available training pair.
    scene, models, fit_report = fit(config, overlaps_by_window[config['sample_window_size']])
    report = dict(parameters=config, strengths=strengths, fit=fit_report, tuning=dict(
        split=split, selected_mae_dn=winner['validation_mae_dn'], trials=trials,
        objective='mean absolute difference across jointly valid native pixels and all bands',
        candidate_budget=options['max_candidates'], validation_guard=options['validation_guard'],
    ))
    return scene, {i: model.with_strengths(strengths) for i, model in models.items()}, report
