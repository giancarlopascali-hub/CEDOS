import { exportCsvRows } from '../utils.js';

// Use the grids and sampled overlays from the displayed fit. A fresh model run
// can select different historical observations, even with identical controls.
export function surfaceCsvRows(traces, result, settings) {
    const grid = traces[0];
    const isSurface = grid.type === 'surface';
    const isTransfer = Array.isArray(settings.priors);
    const xLabel = result.x_feat ?? result.x_label;
    const yLabel = result.y_feat ?? result.y_label;
    const colorLabel = result.color_obj ?? result.color_label;
    const zLabel = result.z_axis ?? result.z_label ?? colorLabel;
    const rows = [[
        'Record type', 'Experiment ID', `X: ${xLabel}`, `Y: ${yLabel}`,
        ...(isSurface ? [`Z: ${zLabel}`] : []), `Color: ${colorLabel}`,
        'Slice membership', 'Experiment conditions', ...(isTransfer ? ['Transfer weight'] : []),
        'Setting', 'Setting value'
    ]];
    const isVisible = trace => trace.visible !== false && trace.visible !== 'legendonly';
    if (isVisible(grid)) {
        grid.y.forEach((y, i) => grid.x.forEach((x, j) => {
            const z = grid.z[i][j];
            rows.push(['Prediction', '', x, y, ...(isSurface ? [z] : []),
                isSurface ? grid.surfacecolor[i][j] : z, '', '', ...(isTransfer ? [''] : []), '', '']);
        }));
    }
    const observations = new Map((result.experiments || []).map(exp => [exp.exp_id, exp]));
    for (const trace of traces.slice(1).filter(isVisible)) {
        trace.customdata.forEach(([id], index) => {
            const exp = observations.get(id);
            // Null coordinate values produce no marker in Plotly's 3D view.
            if (isSurface && trace.z[index] == null) return;
            rows.push(['Experiment', id, trace.x[index], trace.y[index], ...(isSurface ? [trace.z[index]] : []),
                exp.color, exp.in_slice ? 'In slice' : 'Off slice', exp.conditions,
                ...(isTransfer ? [exp.weight] : []), '', '']);
        });
    }
    // Settings get their own records so even long molecular or sequence priors
    // appear just once, rather than once per grid point.
    const setting = (name, value) => {
        const row = Array(rows[0].length).fill('');
        row[0] = 'Setting';
        row[row.length - 2] = name;
        row[row.length - 1] = value;
        rows.push(row);
    };
    setting('Grid resolution', settings.resolution);
    setting('Kernel', settings.tweaks.kernel);
    for (const [name, value] of Object.entries(settings.fixed_values)) setting(`Fixed: ${name}`, value);
    for (const [name, value] of Object.entries(result.slice_targets || {})) setting(`Overlay slice: ${name}`, value);
    if (isTransfer) {
        setting('Prior combination', settings.prior_combine);
        setting('Maximum GP rows', settings.tweaks.max_gp_rows);
        settings.priors.forEach(prior => setting(`Prior: ${prior.name}`, JSON.stringify(prior)));
    }
    return rows;
}

export function surfaceCsvControl(module) {
    let revision = 0;
    const button = () => document.getElementById(`${module}-surface-csv`);
    function invalidate() {
        revision += 1;
        const el = button();
        if (el) {
            el.disabled = true;
            el.onclick = null;
        }
    }
    return {
        invalidate,
        begin() {
            invalidate();
            const version = revision;
            return () => version === revision;
        },
        observeControls(cancelPlot) {
            const controls = document.getElementById(`${module}-vis-controls`);
            function markDirty() {
                invalidate();
                const view = document.getElementById(`${module}-vis-type-select`)?.value;
                if (view !== 'contour' && view !== 'surface') return;
                if (!controls?.querySelector('button[id$="-update-btn"]')) return;
                void cancelPlot();
                const plot = document.getElementById(`${module}-${view}-plot`);
                if (plot) {
                    window.Plotly?.purge(plot);
                    const name = module === 'bo' ? 'BO' : 'TransBO';
                    plot.textContent = `${name} settings changed or the dataset was updated. Select Calculate & Update to refresh this plot.`;
                }
            }
            // Axis/objective changes start a calculation. Fixed values and grid
            // resolution wait for Calculate & Update, so invalidate them here.
            for (const event of ['input', 'change']) controls?.addEventListener(event, e => {
                if (e.target.matches('input, select') &&
                    (e.target.id.endsWith('-res') || e.target.hasAttribute('data-feat'))) markDirty();
            });
            document.addEventListener('cedos:dataset-changed', markDirty);
            document.addEventListener('cedos:config-changed', markDirty);
        },
        enable(plot, traces, result, settings) {
            const el = button();
            if (!el) return;
            el.disabled = false;
            el.onclick = () => {
                const view = traces[0].type === 'contour' ? 'Contour' : 'Surface';
                const name = module === 'bo' ? 'BO' : 'TransBO';
                exportCsvRows(surfaceCsvRows(plot.data || traces, result, settings), `${name}_${view}.csv`);
            };
        }
    };
}
