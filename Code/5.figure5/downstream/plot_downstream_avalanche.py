from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


STAGE = 'downstream'
YEARS = (2015, 2018, 2021, 2025)
GAMMAS = (2, 4, 7, 10)
BETA = 0.001
COLORS = ('#2d6334', '#a52524', '#b15c25', '#003152')
BACKGROUND = '#FFFFFF'
HS_CODES = {
    'upstream': {253090},
    'midstream': {280519, 282520, 282690, 282739, 283691, 293190},
    'downstream': {850760},
}


def identifiable_economy(iso):
    # S19 is Comtrade's separately identified reporting economy "Other Asia, nes".
    # Anonymous regional and residual categories are not individual economies.
    return (len(iso) == 3 and iso.isalpha() and iso.isupper()) or iso == 'S19'


def read_and_reconcile(input_dir):
    input_dir = Path(input_dir)
    if STAGE == 'upstream':
        paths = [input_dir / '1.xlsx']
    elif STAGE == 'downstream':
        paths = [input_dir / '3.xlsx']
    else:
        paths = [input_dir / f'TradeData ({i}).xlsx' for i in range(1, 7)]
    columns = ['typeCode', 'freqCode', 'refYear', 'flowCode', 'reporterCode',
               'reporterISO', 'reporterDesc', 'partnerCode', 'partnerISO',
               'partnerDesc', 'cmdCode', 'partner2Code', 'customsCode',
               'motCode', 'primaryValue']
    frames, files = [], []
    for path in paths:
        frame = pd.read_excel(path, sheet_name=0, usecols=columns, engine='openpyxl')
        frames.append(frame)
        files.append({'path': str(path), 'rows': len(frame),
                      'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    raw = pd.concat(frames, ignore_index=True)
    for field in ['refYear', 'reporterCode', 'partnerCode', 'cmdCode', 'partner2Code', 'motCode']:
        raw[field] = pd.to_numeric(raw[field], errors='raise').astype(int)
    raw['primaryValue'] = pd.to_numeric(raw['primaryValue'], errors='raise')
    if not np.isfinite(raw.primaryValue).all() or raw.primaryValue.lt(0).any():
        raise ValueError('Source contains non-finite or negative trade values.')
    scope = (raw.typeCode.eq('C') & raw.freqCode.eq('A') & raw.refYear.isin(YEARS)
             & raw.cmdCode.isin(HS_CODES[STAGE]) & raw.flowCode.isin(['X', 'M'])
             & raw.partner2Code.eq(0) & raw.customsCode.eq('C00') & raw.motCode.eq(0))
    data = raw.loc[scope].copy()
    if set(data.refYear) != set(YEARS) or set(data.cmdCode) != HS_CODES[STAGE]:
        raise ValueError('Missing study years or product codes.')
    if data[['reporterISO', 'partnerISO']].isna().any().any():
        raise ValueError('Missing economy identifiers.')
    if data.duplicated(['refYear', 'cmdCode', 'flowCode', 'reporterCode', 'partnerCode']).any():
        raise ValueError('Duplicate product/year/direction reports require inspection.')
    world = data.partnerCode.eq(0)
    detail = data.loc[~world].copy()

    def orient(part, export):
        part = part.copy()
        a, b = ('reporter', 'partner') if export else ('partner', 'reporter')
        part['source_code'], part['target_code'] = part[a+'Code'], part[b+'Code']
        part['source'], part['target'] = part[a+'ISO'], part[b+'ISO']
        part['source_name'], part['target_name'] = part[a+'Desc'], part[b+'Desc']
        return part.rename(columns={'primaryValue': 'amount'})[
            ['refYear', 'cmdCode', 'source_code', 'target_code', 'source',
             'target', 'source_name', 'target_name', 'amount']]

    x = orient(detail.loc[detail.flowCode.eq('X')], True)
    m = orient(detail.loc[detail.flowCode.eq('M')], False)
    keys = ['refYear', 'cmdCode', 'source_code', 'target_code']
    joined = x.merge(m, on=keys, how='outer', suffixes=('_x', '_m'), validate='one_to_one')
    has_x, has_m = joined.amount_x.notna(), joined.amount_m.notna()
    if (has_x & has_m & joined.amount_x.eq(0) & joined.amount_m.gt(0)).any():
        raise ValueError('Explicit zero export conflicts with positive mirror import.')
    result = joined[keys].copy()
    result['value_usd'] = joined.amount_x.where(has_x, joined.amount_m)
    for field in ['source', 'target', 'source_name', 'target_name']:
        result[field] = joined[field+'_x'].where(has_x, joined[field+'_m'])
    result['chosen_report'] = np.where(has_x, 'export', 'mirror_import')
    result['raw_export_value_usd'], result['raw_import_value_usd'] = joined.amount_x, joined.amount_m
    result = result.sort_values(keys).reset_index(drop=True)
    assert len(x) + int((~has_x & has_m).sum()) == len(result)
    assert int((has_x & has_m).sum()) + int((~has_x & has_m).sum()) == len(m)
    audit = {'stage': STAGE, 'source_files': files, 'raw_rows': len(raw),
             'scope_rows': len(data), 'outside_scope_rows': int((~scope).sum()),
             'world_rows_not_recounted': int(world.sum()),
             'export_rows': len(x), 'import_rows': len(m), 'union_records': len(result),
             'matched_pairs': int((has_x & has_m).sum()),
             'import_only_pairs': int((~has_x & has_m).sum()),
             'reconciliation': 'Keep export when present; otherwise use the observed mirror import. Reconcile per HS6 before summing products; never sum mirror reports.',
             'all_in_scope_non_world_reports_accounted_for': True}
    return result, audit


def build_matrix(records, year):
    part = records.loc[records.refYear.eq(year)].copy()
    self_report = part.source_code.eq(part.target_code)
    named = part.source.map(identifiable_economy) & part.target.map(identifiable_economy)
    unnamed = ~self_report & ~named
    eligible = ~self_report & named
    selected = part.loc[eligible & part.value_usd.gt(0)]
    codes = sorted(set(selected.source_code) | set(selected.target_code))
    index = {code: i for i, code in enumerate(codes)}
    names, isos = {}, {}
    for side in ['source', 'target']:
        for code, iso, name in selected[[side+'_code', side, side+'_name']].itertuples(index=False, name=None):
            if code in isos and isos[code] != iso:
                raise ValueError('Inconsistent identifiers for one economy code.')
            isos[code], names[code] = str(iso), str(name)
    w = np.zeros((len(codes), len(codes)), dtype=np.float64)
    for source, target, value in selected[['source_code', 'target_code', 'value_usd']].itertuples(index=False, name=None):
        w[index[source], index[target]] += value
    assert not np.any(np.diag(w)) and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(), selected.value_usd.sum(), rtol=1e-12, atol=.001)
    accounted = part.loc[self_report, 'value_usd'].sum() + part.loc[unnamed, 'value_usd'].sum() + w.sum()
    np.testing.assert_allclose(accounted, part.value_usd.sum(), rtol=1e-12, atol=.001)
    audit = {'year': year, 'nodes': len(codes), 'positive_directed_edges': int((w > 0).sum()),
             'union_usd_before_model_filters': float(part.value_usd.sum()),
             'self_partner_records': int(self_report.sum()),
             'self_partner_usd_not_used_as_cross_border_exposure': float(part.loc[self_report, 'value_usd'].sum()),
             'unidentified_category_records': int(unnamed.sum()),
             'unidentified_category_usd_not_modelled_as_economies': float(part.loc[unnamed, 'value_usd'].sum()),
             'model_usd': float(w.sum()),
             'model_share_of_reconciled_value': float(w.sum()/part.value_usd.sum()),
             'zero_value_eligible_records': int((eligible & part.value_usd.eq(0)).sum()),
             'unidentified_categories': sorted(set(part.loc[unnamed, 'source_name'].where(~part.loc[unnamed, 'source'].map(identifiable_economy)).dropna())
                                              | set(part.loc[unnamed, 'target_name'].where(~part.loc[unnamed, 'target'].map(identifiable_economy)).dropna())),
             'nodes_data': [{'code': c, 'iso': isos[c], 'name': names[c]} for c in codes],
             'top60_selection': False, 'other_pooling': False}
    exclusions = part.loc[self_report | unnamed].copy()
    exclusions['reason'] = np.where(self_report.loc[exclusions.index], 'self_partner_not_cross_border', 'unidentified_statistical_category')
    return w, codes, isos, names, audit, exclusions


def simulate(w, gamma, beta=BETA):
    # Each source country is shocked once in a separate, reset experiment.
    # alpha*sum_i(W_ij for failed suppliers i) >= beta*(initial_import_j+initial_export_j)
    alpha = gamma * beta
    if not 0 < alpha <= 1 or beta <= 0:
        raise ValueError('Invalid shock or threshold parameter.')
    n = len(w)
    imports = w.sum(axis=0)
    exports = w.sum(axis=1)
    threshold = beta * (imports + exports)
    if n == 0 or np.any(threshold <= 0):
        raise ValueError('Every simulated node must have positive observed trade.')
    shock = alpha * w
    results = []
    for seed in range(n):
        failed = np.zeros(n, dtype=bool)
        failed[seed] = True
        failure_round = np.full(n, -1, dtype=int)
        failure_round[seed] = 0
        frontier = np.array([seed], dtype=int)
        import_loss = np.zeros(n, dtype=np.float64)
        rounds = 0
        while len(frontier):
            # A newly abnormal supplier reduces each export edge once.
            import_loss += shock[frontier].sum(axis=0)
            new = np.flatnonzero((~failed) & (import_loss >= threshold))
            if not len(new):
                break
            rounds += 1
            failed[new] = True
            failure_round[new] = rounds
            frontier = new
        size = int(failed.sum())
        assert 1 <= size <= n and size == int((failure_round >= 0).sum())
        results.append({'seed_index': seed, 'size': size, 'rounds': rounds,
                        'failure_round': failure_round.tolist()})
    return results


def cumulative_counts(sizes):
    sizes, counts = np.unique(np.asarray(sizes, dtype=int), return_counts=True)
    cumulative = np.cumsum(counts[::-1])[::-1]
    assert np.all(np.diff(cumulative) <= 0)
    return sizes, cumulative


def plot_figure(annual, output_dir, audit_dir=None):
    import os
    import sys

    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                         'font.size': 7, 'mathtext.fontset': 'dejavusans',
                         'axes.unicode_minus': True, 'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'figure.facecolor': BACKGROUND, 'axes.facecolor': BACKGROUND,
                         'savefig.facecolor': BACKGROUND, 'axes.labelcolor': '#222222',
                         'text.color': '#222222', 'xtick.color': '#333333', 'ytick.color': '#333333'})
    # A display window only: all sources and complete cascade results are still computed.
    x_view, y_view = (0, 80), (0, 60)
    fig, axes = plt.subplots(2, 2, figsize=(180/25.4, 132/25.4))
    fig.subplots_adjust(left=.105, right=.985, bottom=.115, top=.87, hspace=.42, wspace=.28)
    linestyles = ('-', (0, (4, 2)), (0, (4, 1.5, 1, 1.5)), (0, (1, 1.6)))
    curves, rendered_lines = [], []
    for k, (ax, year) in enumerate(zip(axes.flat, YEARS)):
        for gi, gamma in enumerate(GAMMAS):
            sizes = [row['size'] for row in annual[year]['simulations'][gamma]]
            x, y = cumulative_counts(sizes)
            # Inclusive reverse cumulative counts are left-continuous between attained sizes.
            artist, = ax.step(x, y, where='pre', color=COLORS[gi], linewidth=.65,
                              linestyle=linestyles[gi], solid_capstyle='butt',
                              dash_capstyle='butt', label=rf'$\alpha/\beta={gamma}$',
                              zorder=5-gi, rasterized=True)
            curve = {'year': year, 'gamma': gamma, 'x': x.tolist(), 'y': y.tolist()}
            curves.append(curve)
            rendered_lines.append({'year': year, 'gamma': gamma,
                                   'x': artist.get_xdata().tolist(),
                                   'y': artist.get_ydata().tolist(),
                                   'drawstyle': artist.get_drawstyle()})
        ax.set_xlim(*x_view)
        ax.set_ylim(*y_view)
        ax.xaxis.set_major_locator(MultipleLocator(20))
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.set_xlabel('Avalanche size, A', fontsize=7.5, labelpad=3)
        ax.set_ylabel('Cumulative count, C(A)', fontsize=7.5, labelpad=3)
        ax.text(0, 1, chr(97+k), transform=ax.transAxes,
                ha='left', va='bottom', fontsize=9, fontweight='bold')
        ax.annotate(str(year), xy=(0, 1), xycoords='axes fraction',
                    xytext=(16, 0), textcoords='offset points',
                    ha='left', va='bottom', fontsize=8)
        for side in ['top', 'right']:
            ax.spines[side].set_visible(False)
        for side in ['left', 'bottom']:
            ax.spines[side].set_linewidth(.5)
            ax.spines[side].set_color('#555555')
        ax.tick_params(direction='out', length=2, width=.5, labelsize=6.7, pad=2)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#E6E6E6', linewidth=.3)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.55, .985),
               ncol=4, frameon=False, fontsize=7.2, handlelength=2.8,
               columnspacing=1.8, borderaxespad=0, handletextpad=.6)
    fig.canvas.draw()
    qa_scripts = os.environ.get('FIGURE_QA_SCRIPTS')
    if qa_scripts:
        sys.path.insert(0, qa_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, axes=list(axes.flat), panel_ids=list('abcd'), strict=True,
            require_panel_labels=True, tolerance_pt=1.5, gutter_tolerance_pt=1.5,
            json_out=(Path(audit_dir)/'alignment.json') if audit_dir else None)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f'{STAGE}_avalanche_moderate'
    png = output_dir/f'{stem}.png'
    fig.savefig(png, dpi=600, facecolor=BACKGROUND)
    if audit_dir is not None:
        fig.savefig(Path(audit_dir)/f'{stem}.pdf', dpi=600, facecolor=BACKGROUND)
        fig.savefig(Path(audit_dir)/f'{stem}.svg', dpi=600, facecolor=BACKGROUND)
        views = [{'year': year, 'xlim': list(ax.get_xlim()), 'ylim': list(ax.get_ylim()),
                  'x_tick_interval': 20, 'y_tick_interval': 10}
                 for year, ax in zip(YEARS, axes.flat)]
        (Path(audit_dir)/'view.json').write_text(json.dumps(
            {'local_view_only': True, 'caption_on_canvas': False, 'number_of_axes': len(fig.axes),
             'views': views, 'rendered_lines': rendered_lines}, indent=2), encoding='utf-8')
    plt.close(fig)
    return png, curves



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', type=Path, default=Path('D:/AI'))
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--audit-dir', type=Path, default=None)
    args = parser.parse_args()
    records, source_audit = read_and_reconcile(args.input_dir)
    if args.audit_dir is not None:
        args.audit_dir.mkdir(parents=True, exist_ok=True)
        records.to_csv(args.audit_dir / 'reconciled_product_records.csv', index=False, encoding='utf-8-sig')
    annual, summaries, seed_rows = {}, [], []
    for year in YEARS:
        w, codes, isos, names, audit, exclusions = build_matrix(records, year)
        simulations = {gamma: simulate(w, gamma) for gamma in GAMMAS}
        annual[year] = {'nodes': len(codes), 'simulations': simulations}
        scenario_summaries = []
        for gamma, results in simulations.items():
            sizes = [row['size'] for row in results]
            for row in results:
                code = codes[row['seed_index']]
                seed_rows.append({'year': year, 'gamma': gamma, 'beta': BETA, 'alpha': gamma*BETA,
                                  'seed_code': code, 'seed_iso': isos[code], 'seed_name': names[code],
                                  'size_including_seed': row['size'], 'propagation_rounds': row['rounds']})
            scenario_summaries.append({'gamma': gamma, 'alpha': gamma*BETA, 'beta': BETA,
                                       'trials': len(results), 'maximum_size': max(sizes),
                                       'median_size': float(np.median(sizes)),
                                       'seeds_causing_secondary_failures': sum(s > 1 for s in sizes)})
        for lower, higher in zip(GAMMAS[:-1], GAMMAS[1:]):
            assert all(a['size'] <= b['size'] for a, b in zip(simulations[lower], simulations[higher]))
        audit['scenarios'] = scenario_summaries
        summaries.append(audit)
        if args.audit_dir is not None:
            np.savez_compressed(args.audit_dir / f'{year}_network.npz', weights=w, codes=codes)
            exclusions.to_csv(args.audit_dir / f'{year}_model_exclusions.csv', index=False, encoding='utf-8-sig')
            (args.audit_dir / f'{year}_simulations.json').write_text(json.dumps(
                {'node_codes': codes, 'simulations': simulations}, ensure_ascii=False), encoding='utf-8')
        print(STAGE, year, 'N=', len(codes), 'maximum cascades=',
              [max(row['size'] for row in simulations[g]) for g in GAMMAS], flush=True)
    png, curves = plot_figure(annual, args.output_dir, args.audit_dir)
    if args.audit_dir is not None:
        audit = {'source': source_audit, 'annual': summaries, 'curves': curves,
                 'reference': 'Wang Tao thesis chapter 5, Figs 5.4/5.10/5.16 and appendix pp.205-208.',
                 'method': 'Independent single-source, synchronous supply-shock cascades; each failed supplier reduces exports once; cumulative import loss threshold beta*(M0+E0); seed included in size.',
                 'differences_from_reference': ['Use 2015/2018/2021/2025 supplied data.',
                    'Preserve previous export-priority mirror reconciliation rather than overwrite export with import.',
                    'Use all identifiable economies; exclude self-partner exposure and anonymous categories explicitly.',
                    'English moderate view only: A=0-80, C(A)=0-60; x ticks every 20 and y ticks every 10; no full-range panel or caption. All model outcomes retained.'],
                 'power_law_claim': 'No power-law fit or claim is made.'}
        (args.audit_dir / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf-8')
        pd.DataFrame(seed_rows).to_csv(args.audit_dir / 'seed_results.csv', index=False, encoding='utf-8-sig')
    print(png, flush=True)


if __name__ == '__main__':
    main()
