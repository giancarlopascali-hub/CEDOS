import {
    buildObjectiveTrendTraces, buildGlobalSuccessTrendTraces, getTrendObjectives,
    scoreReference, clearScoreReference
} from './objective_trend.js';
import { exportCsvRows } from '../utils.js';

const views = new Map();

function viewState(module) {
    if (!views.has(module)) views.set(module, { token: 0, selection: null, scope: 'matches' });
    return views.get(module);
}

function invalidateRequests() {
    for (const [module, state] of views) {
        state.token++;
        state.controller?.abort();
        state.controller = null;
        state.scopeCache = null;
        const button = document.getElementById(`${module}-trend-csv`);
        if (button) button.disabled = true;
    }
}

export function initObjectiveTrendViews() {
    document.addEventListener('cedos:invalidated', invalidateRequests);
    document.addEventListener('cedos:dataset-changed', event => {
        if (['Dataset uploaded', 'Dataset cleared'].includes(event.detail?.reason)) {
            clearScoreReference();
            for (const state of views.values()) {
                state.selection = null;
                state.objectiveSet = null;
            }
        }
    });
}

function message(plot, text) {
    try { Plotly.purge(plot); } catch (_) { /* A new chart may not exist yet. */ }
    plot.replaceChildren();
    const paragraph = document.createElement('p');
    paragraph.style.cssText = 'padding:3rem 1rem;text-align:center;color:var(--text-secondary);';
    paragraph.textContent = text;
    plot.appendChild(paragraph);
}

function visibleTrendTraces(plot) {
    return (plot.data || []).filter(trace => trace.visible !== false && trace.visible !== 'legendonly');
}

function downloadTrend(plot, module, objectives, scoreReference, priorSettings) {
    const traces = visibleTrendTraces(plot);
    if (!traces.length) return;
    const scope = plot.layout.meta.scope === 'matches' ? 'Current Prior matches' : 'All data';
    const rows = [['Record type', 'Experiment (dataset row)', 'Objective', 'Series', 'Value',
        'Value observed at row', 'Goal', 'Target', 'Dataset scope', 'Setting', 'Setting value']];
    for (const trace of traces) {
        const { objective, kind, optimizationType } = trace.meta;
        const target = objectives.find(o => o.name === objective)?.target;
        trace.x.forEach((row, i) => {
            rows.push(['Point', row, scoreReference ? 'Global Success (%)' : objective, kind, trace.y[i],
                kind === 'best-so-far' ? trace.customdata[i][0] : row,
                optimizationType, scoreReference ? null : target, scope, '', '']);
        });
    }
    const addSetting = (key, value, objective = {}) => {
        rows.push(['Setting', '', objective.name, '', '', '', objective.type, objective.target, scope, key, value]);
    };
    if (scoreReference) {
        addSetting('Reference experiments', scoreReference.baselineRowCount);
        for (const obj of scoreReference.objectives) {
            // Bounds are frozen, while the current plot can use edited importance values.
            addSetting('Importance', objectives.find(o => o.name === obj.name).importance, obj);
            const units = obj.type === 'target' ? ' (distance to target)' : '';
            const sign = obj.type === 'maximize' ? 1 : -1;
            addSetting('Reference at 0%' + units, sign * obj.worst, obj);
            addSetting('Reference at 100%' + units, sign * obj.best, obj);
        }
    }
    if (priorSettings) {
        addSetting('Prior combination', priorSettings.combine);
        for (const prior of priorSettings.priors) addSetting('Prior: ' + prior.name, JSON.stringify(prior));
    }
    const name = module === 'bo' ? 'BO' : 'TransBO';
    exportCsvRows(rows, `${name}_${scoreReference ? 'Global_success' : 'Objective_trend'}_${scope.replaceAll(' ', '_')}.csv`);
}

function option(value, label) {
    const item = document.createElement('option');
    item.value = value;
    item.textContent = label;
    return item;
}

function updateReferenceDetails(module, isGlobal, reference) {
    const details = document.getElementById(`${module}-trend-reference-details`);
    const reset = document.getElementById(`${module}-trend-reference-reset`);
    details.hidden = !isGlobal;
    reset.hidden = !isGlobal;
    const content = details.querySelector('.trend-reference-content');
    content.replaceChildren();
    if (!isGlobal) return;
    if (reference?.status !== 'ready') {
        content.textContent = reference?.reason || 'A complete measured dataset is needed to set the reference.';
        return;
    }
    const explanation = document.createElement('p');
    explanation.textContent = `Reference fixed from ${reference.baselineRowCount} complete experiments across All data. `
        + '0% is the reference worst and 100% combines the reference best for each objective (or its exact target). '
        + 'New results can exceed 100% or fall below 0%. This is a weighted performance index, not a probability or an Objective Constraint check. '
        + 'These bounds also apply to the estimators, SA and Auto. A new dataset, changed goals or Reset score reference sets new bounds. '
        + 'Changing importance recalculates the scores with the same bounds.';
    content.appendChild(explanation);
    const list = document.createElement('ul');
    for (const objective of reference.objectives) {
        const item = document.createElement('li');
        let bounds;
        if (objective.type === 'target') {
            bounds = `0%: distance ${-objective.worst} from target ${objective.target}; 100%: exact target ${objective.target}`;
        } else {
            const sign = objective.type === 'minimize' ? -1 : 1;
            bounds = `0%: ${sign * objective.worst}; 100%: ${sign * objective.best}`;
        }
        item.textContent = `${objective.name} (${objective.type}) — ${bounds}`;
        list.appendChild(item);
    }
    content.appendChild(list);
}

/** Render both optimizer histories through one view, retaining the same score reference. */
export async function renderObjectiveTrend({ module, makeScopePayload } = {}) {
    const plotId = module === 'bo' ? 'trend-plot' : 'tbo-trend-plot';
    const plot = document.getElementById(plotId);
    const controls = document.getElementById(`${module}-trend-options`);
    if (!plot || !controls) return;
    const state = viewState(module);
    state.render = () => renderObjectiveTrend({ module, makeScopePayload });
    state.controller?.abort();
    const token = ++state.token;
    const csv = document.getElementById(`${module}-trend-csv`);
    csv.disabled = true;
    csv.onclick = null;
    const columns = window.currentColumns || [];
    const data = window.currentData || [];
    const roles = window.columnRoles || {};
    const configs = window.objectiveConfigs || {};
    const objectives = getTrendObjectives(columns, roles, configs);
    const select = document.getElementById(`${module}-trend-objective-select`);
    const info = document.getElementById(`${module}-trend-info`);
    const retry = document.getElementById(`${module}-trend-scope-retry`);
    if (retry) retry.hidden = true;

    if (!controls.dataset.trendInitialized) {
        controls.dataset.trendInitialized = 'true';
        select.addEventListener('change', () => { state.selection = select.value; state.render(); });
        document.getElementById(`${module}-trend-reference-reset`).addEventListener('click', () => {
            if (!window.cedos?.canEditDataset()) {
                window.cedos?.showLockNotice('Wait for the current job or campaign to finish before resetting Global Success.');
                return;
            }
            clearScoreReference();
            // Previous scores are obsolete. Keep the proposals and the raw data.
            window.lastSAResult = null;
            document.getElementById('sa-results-container')?.classList.add('hidden');
            for (const id of ['bo-estimate-results', 'tbo-estimate-results', 'sa-estimate-results',
                'bo-performance-info', 'tbo-validation-container']) {
                document.getElementById(id)?.replaceChildren();
            }
            state.render();
            document.dispatchEvent(new CustomEvent('cedos:score-reference-reset'));
        });
        const scope = document.getElementById(`${module}-trend-scope-select`);
        scope?.addEventListener('change', () => { state.scope = scope.value; state.render(); });
        retry?.addEventListener('click', () => state.render());
    }
    const objectiveSet = JSON.stringify(objectives.map(objective => objective.name));
    if (state.objectiveSet !== objectiveSet) {
        state.objectiveSet = objectiveSet;
        state.selection = objectives.length > 1 ? 'global' : `objective:${objectives[0]?.name}`;
    }
    select.replaceChildren();
    if (objectives.length > 1) {
        select.append(option('global', 'Global Success (%)'), option('all', 'All individual objectives'));
    }
    objectives.forEach(objective => select.appendChild(option(`objective:${objective.name}`, objective.name)));
    select.value = state.selection;
    const isGlobal = state.selection === 'global';
    const reference = scoreReference(data, columns, objectives);
    updateReferenceDetails(module, isGlobal, reference);
    if (!data.length || !objectives.length) {
        info.textContent = '';
        message(plot, !data.length ? 'No data loaded to display trend.' : 'No included objectives to display trend.');
        return;
    }

    const datasetRevision = window.cedos?.datasetRevision;
    const configRevision = window.cedos?.configRevision;
    const isCurrent = () => state.token === token && window.currentModule === module
        && window.cedos?.datasetRevision === datasetRevision
        && window.cedos?.configRevision === configRevision;
    let rowIndices;
    let priorSettings;
    let scopeDescription = `All data: ${data.length} dataset rows.`;
    if (module === 'tbo' && state.scope === 'matches') {
        const cacheKey = `${datasetRevision}:${configRevision}`;
        try {
            let result = state.scopeCache?.key === cacheKey ? state.scopeCache.result : null;
            priorSettings = state.scopeCache?.settings;
            if (!result) {
                info.textContent = 'Checking current Prior matches…';
                message(plot, 'Checking current Prior matches…');
                // Prior Targets can be long sequences; avoid recalculating the
                // full dataset for every character while a user is typing.
                await new Promise(resolve => setTimeout(resolve, 250));
                if (!isCurrent()) return;
                const controller = new AbortController();
                state.controller = controller;
                const payload = makeScopePayload();
                priorSettings = { combine: payload.prior_combine, priors: payload.priors };
                const response = await fetch('/transfer_trend_scope', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload), signal: controller.signal
                });
                result = await response.json();
                if (!response.ok || result.error) throw new Error(result.error || `Prior matching failed (HTTP ${response.status}).`);
                if (!Array.isArray(result.row_indices) || result.row_indices.some(index =>
                    !Number.isInteger(index) || index < 0 || index >= data.length)) {
                    throw new Error('The Prior match response did not identify valid dataset rows.');
                }
                if (!isCurrent()) return;
                state.scopeCache = { key: cacheKey, result, settings: priorSettings };
            }
            rowIndices = result.row_indices;
            scopeDescription = result.prior_count
                ? `Current Prior matches: ${rowIndices.length} of ${data.length} dataset rows, before the GP training cap.`
                : `No active Prior Targets: showing all ${rowIndices.length} valid rows.`;
        } catch (error) {
            if (error.name === 'AbortError' || !isCurrent()) return;
            info.textContent = `Current Prior matches could not be calculated: ${error.message}`;
            message(plot, 'Prior matching is unavailable. Retry, or select All data to view the unfiltered history.');
            if (retry) retry.hidden = false;
            return;
        }
    }
    if (!isCurrent()) return;
    const traces = isGlobal
        ? buildGlobalSuccessTrendTraces(columns, data, roles, configs, reference, { rowIndices })
        : buildObjectiveTrendTraces(columns, data, roles, configs, {
            rowIndices, objectiveNames: state.selection === 'all' ? undefined : [state.selection.slice('objective:'.length)]
        });
    if (isGlobal && reference.status !== 'ready') {
        info.textContent = `${scopeDescription} ${reference.reason}`;
        message(plot, 'Global Success is waiting for a usable reference. Select an individual objective to inspect its measurements.');
        return;
    }
    if (!traces.length) {
        info.textContent = `${scopeDescription} No ${isGlobal ? 'complete experiments' : 'numeric measurements'} to plot.`;
        message(plot, rowIndices?.length === 0 ? 'No rows match the current Prior Targets.'
            : isGlobal ? 'Global Success requires every included objective to have a measured value in the same experiment.'
                : 'The selected objectives contain no numeric measurements.');
        return;
    }
    info.textContent = `${scopeDescription} ` + (isGlobal
        ? `${traces[0].x.length} complete experiments shown. Scores use a fixed reference; values above 100% show improvement beyond it. Missing objectives are omitted.`
        : 'Measurements are unconnected points; solid steps show best so far. Each objective is tracked independently.');
    const layout = {
        title: { text: isGlobal ? 'Global Success — fixed reference' : state.selection === 'all' ? 'Objectives Trend' : `Trend: ${state.selection.slice('objective:'.length)}` },
        autosize: true, height: 400, margin: { l: 65, r: 40, t: 65, b: 80 },
        xaxis: { title: 'Experiment (dataset row)' },
        yaxis: isGlobal ? { title: 'Global Success (%)', ticksuffix: '%' } : {},
        legend: { orientation: 'h', y: -0.25, groupclick: 'toggleitem' },
        meta: { scope: module === 'tbo' ? state.scope : 'all', globalSuccessReference: isGlobal ? reference : null }
    };
    // Finish an older Plotly draw before painting the newest selection.
    state.plotQueue = (state.plotQueue || Promise.resolve()).catch(() => {}).then(async () => {
        if (!isCurrent()) return;
        try {
            try { Plotly.purge(plot); } catch (_) { /* First render. */ }
            plot.replaceChildren();
            await Plotly.newPlot(plot, traces, layout, { responsive: true });
            if (isCurrent()) {
                csv.onclick = () => {
                    if (isCurrent()) downloadTrend(plot, module, objectives, layout.meta.globalSuccessReference, priorSettings);
                };
                const updateExport = () => {
                    if (isCurrent()) csv.disabled = visibleTrendTraces(plot).length === 0;
                };
                updateExport();
                plot.on?.('plotly_restyle', updateExport);
                // Plotly schedules the resize. A tab switch can hide this plot before it runs.
                try { Promise.resolve(Plotly.Plots.resize(plot)).catch(() => {}); } catch (_) { /* Already hidden. */ }
            }
        } catch (error) {
            if (isCurrent()) {
                info.textContent = `The trend could not be drawn: ${error.message}`;
                message(plot, 'The chart is unavailable. Check the connection and select the view again.');
            }
        }
    });
    await state.plotQueue;
}
