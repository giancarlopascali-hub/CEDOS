import { requestScoreReference, formatSuccess } from './objective_trend.js';
import {
    safeJson,
    escapeHtmlAttribute,
    exportCsvRows,
    wireSelectAll,
    rebalanceObjectiveConfigs,
    submitAndPollJob,
    cancelBackgroundJob
} from '../utils.js';
import { columnRoleForModule, saFeatureConfig } from '../cedos.js';

function _downloadCSV(rows, name) {
    exportCsvRows(rows, name.replace(/[^a-zA-Z0-9_\-]/g, '_') + '.csv');
}

function plotOptions(keys, label = key => key) {
    return keys.map(key => new Option(label(key), key).outerHTML).join('');
}

// These functions also run in the downloaded HTML, using its embedded plot data.
function bindSACsv(button, action) {
    if (!button) return;
    button.disabled = !action;
    button.onclick = action;
}

function downloadCorrelationCsv(trace) {
    const rows = [['Feature / Objective', ...trace.y]];
    trace.x.forEach((feature, i) => {
        rows.push([feature, ...trace.z.map(row => row[i]?.toFixed(4))]);
    });
    _downloadCSV(rows, 'SA_Numerical_Correlation');
}

function downloadInteractionCsv(data, pair, objective) {
    const rows = [[pair.split(' vs ').join(' \\ ') + ' (success %)', ...data.x]];
    data.y.forEach((level, i) => rows.push([level, ...data.z[i].map(v => v?.toFixed(4))]));
    _downloadCSV(rows, `SA_CatInteraction_${pair}_${objective}`);
}

function downloadParcoordsCsv(trace, objective) {
    const axes = trace.dimensions.filter(d => d.visible !== false);
    if (!axes.length) return;
    const rows = [axes.map(axis => axis.label)];
    const brushes = axes.filter(d => d.constraintrange?.length).map(axis => ({
        values: axis.values,
        ranges: Array.isArray(axis.constraintrange[0]) ? axis.constraintrange : [axis.constraintrange]
    }));
    for (let i = 0; i < axes[0].values.length; i++) {
        if (!brushes.every(({ values, ranges }) => Number.isFinite(values[i]) &&
            ranges.some(([a, b]) => values[i] >= Math.min(a, b) && values[i] <= Math.max(a, b)))) continue;
        rows.push(axes.map(axis => axis.ticktext
            ? axis.ticktext[axis.tickvals.indexOf(axis.values[i])] ?? ''
            : axis.values[i]));
    }
    _downloadCSV(rows, `SA_ParCoords_${objective}`);
}

function downloadImportanceCsv(plot, objective) {
    const rows = [['Feature', 'Importance (%)'], ...plot.sortedEntries.map(([f, v]) => [f, v?.toFixed(4)])];
    _downloadCSV(rows, `SA_Importance_${objective}`);
}

function downloadShapCsv(plot, objective, chart) {
    const range = chart?._fullLayout?.xaxis?.range ?? plot.shapLayout?.xaxis?.range;
    const rows = [['Feature', 'Feature_Value', 'SHAP_Value', 'In_Display_Range']];
    const sd = plot.rawShapData;
    sd.features.forEach((feat, i) => {
        sd.shap_values[i].forEach((v, j) => {
            const visible = Number.isFinite(v) && (!range || (v >= Math.min(...range) && v <= Math.max(...range)));
            rows.push([feat, sd.feature_values[i][j], v?.toFixed(6), visible]);
        });
    });
    _downloadCSV(rows, `SA_SHAP_${objective}`);
}

function saFeatureColumns() {
    return window.currentColumns.filter(col => columnRoleForModule(col, 'sa') === 'feature');
}

export function renderSASetup() {
    const list    = document.getElementById('sa-features-list');
    const objList = document.getElementById('sa-objectives-list');

    let featHtml = '';
    saFeatureColumns().forEach(col => {
        const cfg = saFeatureConfig(col);
        const name = escapeHtmlAttribute(col);
        featHtml += `<tr>
            <td>${name}</td>
            <td><select class="sa-f-type" data-col="${name}" onchange="window.syncSAFeatureConfig(this.dataset.col, 'type')">
                <option value="continuous" ${cfg.type === 'continuous' ? 'selected' : ''}>Numerical</option>
                <option value="discrete"   ${cfg.type === 'discrete'   ? 'selected' : ''}>Discrete</option>
                <option value="categorical"${cfg.type === 'categorical'? 'selected' : ''}>Categorical</option>
            </select></td>
            <td><input type="checkbox" class="sa-f-include" data-col="${name}" ${cfg.included ? 'checked' : ''} onchange="window.syncSAFeatureConfig(this.dataset.col, 'include')"> Include</td>
        </tr>`;
    });
    list.innerHTML = featHtml;

    let objHtml    = '';
    const selectedObjs = window.currentColumns.filter(col => window.columnRoles[col] === 'objective');
    selectedObjs.forEach(col => {
        const cfg       = window.objectiveConfigs[col] || { type: 'maximize', target: '', importance: (100/selectedObjs.length).toFixed(1), included: true };
        const isDisabled = !cfg.included;
        objHtml += `<tr class="${isDisabled ? 'row-disabled' : ''}">
            <td>${col}</td>
            <td><select class="sa-o-type" data-col="${col}" onchange="window.syncObjectiveConfig('${col}', 'sa', 'type'); window.toggleRowTarget(this)" ${isDisabled ? 'disabled' : ''}>
                <option value="maximize" ${cfg.type === 'maximize' ? 'selected' : ''}>maximize</option>
                <option value="minimize" ${cfg.type === 'minimize' ? 'selected' : ''}>minimize</option>
                <option value="target"   ${cfg.type === 'target'   ? 'selected' : ''}>target</option>
            </select></td>
            <td><input type="text" class="sa-o-target ${cfg.type === 'target' ? '' : 'hidden'}" data-col="${col}" value="${cfg.target ?? ''}" placeholder="Target" onchange="window.syncObjectiveConfig('${col}', 'sa', 'target')" ${isDisabled ? 'disabled' : ''}></td>
            <td><input type="number" class="sa-o-importance" data-col="${col}" value="${cfg.importance}" onchange="window.syncObjectiveConfig('${col}', 'sa', 'importance')" ${isDisabled ? 'disabled' : ''}></td>
            <td><input type="checkbox" class="sa-o-include" data-col="${col}" ${cfg.included ? 'checked' : ''} onchange="window.syncObjectiveConfig('${col}', 'sa', 'include')"> Include</td>
        </tr>`;
    });
    objList.innerHTML = objHtml;

    // --- Select-all / deselect-all for SA Features ---
    wireSelectAll(
        'sa-select-all-features',
        '#sa-features-list .sa-f-include',
        (columns, checked) => {
            columns.forEach(col => {
                (window.saFeatureConfigs[col] ??= {}).included = checked;
            });
            renderSASetup();
        }
    );

    // --- Select-all / deselect-all for SA Objectives ---
    wireSelectAll(
        'sa-select-all-objectives',
        '#sa-objectives-list .sa-o-include',
        (columns, checked) => {
            columns.forEach(col => {
                if (window.objectiveConfigs[col]) {
                    window.objectiveConfigs[col].included = checked;
                }
            });
            rebalanceObjectiveConfigs();
            renderSASetup();
        }
    );
    window.refreshObjectiveConstraintRows?.('sa');
}

let activeSAJobId = null;
let saAbortController = null;
let saCancellationRequested = false;
let activeSAEstimateJobId = null;

function waitForPoll(milliseconds, signal) {
    return new Promise((resolve, reject) => {
        const timer = setTimeout(resolve, milliseconds);
        signal?.addEventListener('abort', () => {
            clearTimeout(timer);
            reject(new DOMException('Aborted', 'AbortError'));
        }, { once: true });
    });
}

export async function abortSA() {
    if (!activeSAJobId && !saAbortController) return;
    saCancellationRequested = true;
    const abortButton = document.getElementById('sa-abort-btn');
    if (abortButton) abortButton.disabled = true;
    const statusText = document.getElementById('sa-status-text');
    if (statusText) statusText.textContent = 'Requesting cancellation...';
    if (activeSAJobId) {
        try {
            await fetch(`/sa_cancel/${encodeURIComponent(activeSAJobId)}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' }
            });
        } catch (error) {
            console.warn('Unable to send SA cancellation request:', error);
        }
    }
    saAbortController?.abort();
}


export async function runSA() {
    const features = Array.from(document.querySelectorAll('.sa-f-include:checked')).map(cb => {
        const row = cb.closest('tr');
        return {
            name:  cb.dataset.col,
            type:  row.querySelector('.sa-f-type').value
        };
    });

    const objectives = Array.from(document.querySelectorAll('#sa-objectives-list tr'))
        .filter(tr => tr.querySelector('.sa-o-include').checked)
        .map(tr => ({
            name:       tr.querySelector('.sa-o-type').dataset.col,
            type:       tr.querySelector('.sa-o-type').value,
            target:     tr.querySelector('.sa-o-target').value,
            importance: tr.querySelector('.sa-o-importance').value
        }));

    window.saSelectedObjectives = objectives.map(o => o.name);
    window.saSelectedFeatures   = features.map(f => f.name);

    let objectiveConstraints;
    try {
        objectiveConstraints = window.collectObjectiveConstraints?.('sa') || [];
    } catch (error) {
        alert(error.message);
        return;
    }

    const tweaks = {
        score_reference: requestScoreReference(objectives),
        model: document.getElementById('sa-model-select').value,
        params: {
            n_estimators: document.getElementById('sa-rf-trees').value,
            max_depth:    document.getElementById('sa-rf-depth').value,
            mlp_layers:   document.getElementById('sa-mlp-layers').value,
            mlp_iter:     document.getElementById('sa-mlp-iter').value
        },
        objective_constraints: objectiveConstraints
    };

    const runBtn = document.getElementById('sa-run-btn');
    const progressContainer = document.getElementById('sa-progress-container');
    const progressBar = document.getElementById('sa-progress-bar');
    const statusText = document.getElementById('sa-status-text');
    const timerText = document.getElementById('sa-timer-text');
    const abortButton = document.getElementById('sa-abort-btn');

    if (runBtn) runBtn.disabled = true;
    if (abortButton) abortButton.disabled = false;
    if (progressContainer) progressContainer.classList.remove('hidden');
    document.getElementById('sa-results-container')?.classList.add('hidden');
    document.getElementById('sa-estimate-results').innerHTML = '';

    const startTime = Date.now();
    const tickerInterval = setInterval(() => {
        const elapsedSec = Math.round((Date.now() - startTime) / 1000);
        if (timerText) timerText.textContent = `${elapsedSec}s`;
    }, 400);

    saCancellationRequested = false;
    saAbortController = new AbortController();
    window.saAbortController = saAbortController;
    window.currentAbortController = saAbortController;
    try {
        const res = await fetch('/sa_submit', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({ data: window.currentData, columns: window.currentColumns, features, objectives, tweaks }),
            signal: saAbortController.signal
        });
        const submitted = await safeJson(res);
        if (!res.ok || submitted.error) throw new Error(submitted.error || 'Unable to start analysis.');
        activeSAJobId = submitted.job_id;

        let result = null;
        while (!result) {
            await waitForPoll(1500, saAbortController.signal);
            const statusResponse = await fetch(
                `/sa_status/${encodeURIComponent(activeSAJobId)}`,
                { signal: saAbortController.signal }
            );
            const status = await safeJson(statusResponse);
            if (!statusResponse.ok || (status.error && status.status !== 'cancelled')) {
                throw new Error(status.error || 'Unable to read analysis status.');
            }
            if (statusText && status.phase) statusText.textContent = status.phase;
            if (progressBar) progressBar.style.width = `${Math.max(0, Math.min(100, status.percent || 0))}%`;
            if (status.status === 'completed') {
                result = status.result;
            } else if (status.status === 'failed') {
                throw new Error(status.error || 'Statistical analysis failed.');
            } else if (status.status === 'cancelled') {
                saCancellationRequested = true;
                throw new DOMException('Analysis aborted by user.', 'AbortError');
            }
        }

        renderSAResults(result);
    } catch(err) {
        if (err.name === 'AbortError' || saCancellationRequested) {
            if (statusText) statusText.textContent = 'Analysis aborted by user.';
            setTimeout(() => progressContainer?.classList.add('hidden'), 1200);
            console.log('SA calculation aborted by user.');
        } else {
            alert("Statistical Analysis notice: " + err.message);
            console.error(err);
        }
    } finally {
        clearInterval(tickerInterval);
        if (progressContainer && !saCancellationRequested) progressContainer.classList.add('hidden');
        if (runBtn) runBtn.disabled = false;
        if (abortButton) abortButton.disabled = true;
        activeSAJobId = null;
        saAbortController = null;
        window.saAbortController = null;
        window.currentAbortController = null;
    }
}

function purgeAllPlots(container) {
    if (!container) return;
    const plots = container.data ? [container] : container.querySelectorAll('.js-plotly-plot');
    plots.forEach(el => {
        try { Plotly.purge(el); } catch (e) {}
    });
}

export function renderSAResults(result) {
    window.lastSAResult = result;
    document.getElementById('sa-results-container').classList.remove('hidden');

    document.getElementById('sa-approximation-notice')?.remove();
    if (result.metadata?.shap_approximated) {
        const notice = document.createElement('div');
        notice.id = 'sa-approximation-notice';
        notice.style.cssText = 'margin:0.75rem 0;padding:0.8rem 1rem;border-radius:8px;background:#eff6ff;border:1px solid #93c5fd;color:#1e40af;';
        notice.textContent = `SHAP values were approximated for this ${result.metadata.original_rows}-row dataset using ${result.metadata.shap_background_rows} background rows and ${result.metadata.shap_nsamples} samples.`;
        document.getElementById('sa-results-container')?.prepend(notice);
    }

    // Purge any existing WebGL & SVG Plotly instances to free GPU WebGL contexts
    purgeAllPlots(document.getElementById('sa-parcoords-container'));
    purgeAllPlots(document.getElementById('sa-impact-container'));
    purgeAllPlots(document.getElementById('sa-cat-interactions-container'));
    try { Plotly.purge('sa-num-corr'); } catch(e) {}

    const numCorr  = result.numerical_correlation;
    const numFeats = result.num_features;
    const objNames = result.extended_obj_names;

    if (numFeats.length > 0) {
        const zNum = objNames.map(obj => numFeats.map(f => (numCorr[f] || {})[obj] ?? 0));
        Plotly.newPlot('sa-num-corr',
            [{ z: zNum, x: numFeats, y: objNames, type: 'heatmap',
               colorscale: 'RdBu', zmin: -1, zmax: 1,
               text: zNum.map(row => row.map(v => v.toFixed(2))),
               hovertemplate: 'Feature: %{x}<br>Objective: %{y}<br>Correlation: %{z:.3f}<extra></extra>',
               texttemplate: '%{text}', showscale: true }],
            {
                xaxis: { title: 'Numerical Features',  automargin: true },
                yaxis: { title: 'Success Targets',      automargin: true },
                margin: { l: 150, b: 80, t: 30, r: 50 },
                height: 400
            });

        bindSACsv(document.getElementById('sa-corr-csv-btn'),
            () => downloadCorrelationCsv({x: numFeats, y: objNames, z: zNum}));
    } else {
        document.getElementById('sa-num-corr').innerHTML = '<p class="text-secondary"><i>No numerical features available for correlation.</i></p>';
        const corrBtn = document.getElementById('sa-corr-csv-btn');
        bindSACsv(corrBtn, null);
    }

    const catContainer = document.getElementById('sa-cat-interactions-container');
    const catControls  = document.getElementById('sa-cat-controls');
    catContainer.innerHTML = '';
    catControls.innerHTML  = '';

    // Analysis uses fractions. Keep the plot, exported CSV and HTML report in percent.
    const interactions = result.cat_interactions;
    for (const objectives of Object.values(interactions)) {
        for (const grid of Object.values(objectives)) {
            if (grid.unit === '%') continue;
            grid.z = grid.z.map(row => row.map(v => Number.isFinite(v) ? v * 100 : null));
            grid.unit = '%';
        }
    }
    const pairs        = Object.keys(interactions);

    if (pairs.length > 0) {
        catControls.innerHTML = `<div class="tweak-item">
            <label>Select Pair:</label>
            <select id="sa-cat-pair-select" style="width: 100%;">
                ${plotOptions(pairs)}
            </select>
        </div>
        <div class="tweak-item">
            <label>Select Objective:</label>
            <select id="sa-cat-obj-select" style="width: 100%;">
                ${plotOptions(objNames)}
            </select>
        </div>`;

        const updateInteractionPlot = () => {
            const pair = document.getElementById('sa-cat-pair-select').value;
            const obj  = document.getElementById('sa-cat-obj-select').value;
            const data = (interactions[pair] || {})[obj];
            if (!data) {
                Plotly.purge(catContainer);
                bindSACsv(document.getElementById('sa-cat-csv-btn'), null);
                catContainer.innerHTML = '<p class="text-secondary"><i>No data found for this combination.</i></p>';
                return;
            }
            try { Plotly.purge(catContainer); } catch(e) {}
            const trace = {
                z: data.z, x: data.x, y: data.y,
                type: 'heatmap', colorscale: 'RdBu', colorbar: { ticksuffix: '%' }, hoverongaps: false,
                hovertemplate: `<b>Best Achievement</b><br>${pair.split(' vs ')[1]}: %{x}<br>${pair.split(' vs ')[0]}: %{y}<br>Success: %{z:.2f}%<extra></extra>`
            };
            Plotly.newPlot(catContainer, [trace], {
                title: `Optimal Outcome: ${obj} (Max Success)`,
                xaxis: { title: pair.split(' vs ')[1], automargin: true },
                yaxis: { title: pair.split(' vs ')[0], automargin: true },
                margin: { l: 150, b: 80, t: 50, r: 50 },
                height: 500
            });

            bindSACsv(document.getElementById('sa-cat-csv-btn'), () => downloadInteractionCsv(data, pair, obj));
        };

        document.getElementById('sa-cat-pair-select').addEventListener('change', updateInteractionPlot);
        document.getElementById('sa-cat-obj-select').addEventListener('change',  updateInteractionPlot);
        updateInteractionPlot();
    } else {
        catContainer.innerHTML = '<p class="text-secondary"><i>No categorical interactions possible (requires 2+ categorical features).</i></p>';
        const catCsvBtn = document.getElementById('sa-cat-csv-btn');
        bindSACsv(catCsvBtn, null);
    }

    const parcoordsContainer = document.getElementById('sa-parcoords-container');
    const parcoordsControls  = document.getElementById('sa-parcoords-controls');
    if (parcoordsControls) parcoordsControls.innerHTML = '';
    purgeAllPlots(parcoordsContainer);
    parcoordsContainer.innerHTML = '';

    const featCols = window.saSelectedFeatures || saFeatureColumns();
    const objCols  = (window.saSelectedObjectives || window.currentColumns.filter(c => window.columnRoles[c] === 'objective'));

    // Cache parcoords data for all objectives so report generator can embed them
    window.saParcoordsPlotData = {};

    if (featCols.length > 0 && objCols.length > 0 && window.currentData.length > 0) {
        if (parcoordsControls) {
            parcoordsControls.innerHTML = `<div class="tweak-item" style="max-width: 400px;">
                <label>Select Objective to Color By:</label>
                <select id="sa-parcoords-obj-select" style="width: 100%;">
                    ${plotOptions(objCols)}
                </select>
            </div>`;
        }

        // Build data structure for all objectives
        objCols.forEach(objCol => {
            const plotCols = [...featCols, objCol];
            const dimensions = plotCols.map(col => {
                const colIdx  = window.currentColumns.indexOf(col);
                const rawVals = window.currentData.map(r => r[colIdx]);
                // Filter out null/undefined/empty before deciding if column is categorical.
                // parseFloat(null) === NaN, so a numeric column with missing results would
                // otherwise be misclassified as categorical and rendered with string tick-labels.
                const nonEmptyRaw = rawVals.filter(v => v !== null && v !== undefined && v !== '');
                const numVals     = rawVals.map(v => parseFloat(v));
                const isCat = featCols.includes(col) && Array.isArray(result.cat_features)
                    ? result.cat_features.includes(col) : nonEmptyRaw.some(v => isNaN(parseFloat(v)));

                if (isCat) {
                    const uniqueVals = [...new Set(rawVals.filter(v => v !== '' && v !== null && v !== undefined))];
                    return {
                        label: col,
                        values:   rawVals.map(v => uniqueVals.indexOf(v) >= 0 ? uniqueVals.indexOf(v) : -1),
                        tickvals: uniqueVals.map((_, i) => i),
                        ticktext: uniqueVals,
                        range: [0, Math.max(1, uniqueVals.length - 1)]
                    };
                } else {
                    // Use only the finite (non-null) values for range; map nulls to null so
                    // Plotly skips them rather than snapping them to 0.
                    const cleanVals   = numVals.map(v => isFinite(v) ? v : null);
                    const finiteVals  = cleanVals.filter(v => v !== null);
                    let min = finiteVals.length > 0 ? Math.min(...finiteVals) : 0;
                    let max = finiteVals.length > 0 ? Math.max(...finiteVals) : 1;
                    if (min === max) { min -= 0.5; max += 0.5; }
                    return { label: col, values: cleanVals, range: [min, max] };
                }
            });

            const objIdx    = window.currentColumns.indexOf(objCol);
            const colorVals = window.currentData.map(r => { const v = parseFloat(r[objIdx]); return isFinite(v) ? v : NaN; });
            const finiteColorVals = colorVals.filter(v => isFinite(v));
            let cmin = finiteColorVals.length > 0 ? Math.min(...finiteColorVals) : 0;
            let cmax = finiteColorVals.length > 0 ? Math.max(...finiteColorVals) : 1;
            if (cmin === cmax) { cmin = cmin - 0.5; cmax = cmax + 0.5; }

            window.saParcoordsPlotData[objCol] = {
                plotCols,
                data: [{
                    type: 'parcoords',
                    line: {
                        color: colorVals,
                        colorscale: [
                            [0, '#0d0887'], [0.11, '#46039f'], [0.22, '#7201a8'], [0.33, '#9c179e'],
                            [0.44, '#bd3786'], [0.55, '#d8576b'], [0.66, '#ed7953'], [0.77, '#fb9f3a'],
                            [0.88, '#fdca26'], [1, '#f0f921']
                        ],
                        showscale: true, reversescale: false, opacity: 0.85,
                        cmin, cmax,
                        colorbar: { title: objCol, thickness: 15 }
                    },
                    unselected: { line: { opacity: 0, color: 'rgba(0,0,0,0)' } },
                    dimensions
                }],
                layout: {
                    title: `Parallel Coordinates — Colored by: ${objCol}`,
                    margin: { l: 80, r: 80, t: 80, b: 20 },
                    height: 500
                }
            };
        });

        const renderActiveParcoords = async () => {
            const selectEl = document.getElementById('sa-parcoords-obj-select');
            const objCol   = selectEl ? selectEl.value : objCols[0];
            const pObj     = window.saParcoordsPlotData[objCol];
            if (!pObj) return;

            const pcCsvBtn = document.getElementById('sa-parcoords-csv-btn');
            const isCurrent = () => window.saParcoordsPlotData[objCol] === pObj && selectEl.value === objCol;
            bindSACsv(pcCsvBtn, null);
            try {
                purgeAllPlots(parcoordsContainer);
                await Plotly.newPlot(parcoordsContainer, pObj.data, pObj.layout, { responsive: true });
                if (isCurrent()) bindSACsv(pcCsvBtn, () => downloadParcoordsCsv(parcoordsContainer.data[0], objCol));
            } catch (plotErr) {
                if (!isCurrent()) return;
                console.warn(`Parcoords plot failed for objective "${objCol}":`, plotErr);
                parcoordsContainer.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:100%;color:#94a3b8;font-style:italic;">Could not render parallel coordinates for <b style="margin-left:4px;">${objCol}</b> — insufficient or non-numeric data.</div>`;
            }
        };

        const selectEl = document.getElementById('sa-parcoords-obj-select');
        if (selectEl) selectEl.addEventListener('change', renderActiveParcoords);
        renderActiveParcoords();
    } else {
        parcoordsContainer.innerHTML = '<p class="text-secondary"><i>Parallel coordinates require at least one feature and one objective with experiments loaded.</i></p>';
        const pcCsvBtn = document.getElementById('sa-parcoords-csv-btn');
        bindSACsv(pcCsvBtn, null);
    }

    const impactContainer = document.getElementById('sa-impact-container');
    const impactControls  = document.getElementById('sa-impact-controls');
    if (impactControls) impactControls.innerHTML = '';
    purgeAllPlots(impactContainer);
    impactContainer.innerHTML = '';

    const globalCatMap = {};
    objNames.forEach(obj => {
        const res = result.results[obj];
        if (res && res.shap_data && res.shap_data.features) {
            res.shap_data.features.forEach((feat, i) => {
                const fVals = res.shap_data.feature_values[i];
                let isCategorical = fVals.some(v => isNaN(parseFloat(v)));
                if (isCategorical) {
                    if (!globalCatMap[feat]) {
                        globalCatMap[feat] = new Set();
                    }
                    fVals.forEach(v => globalCatMap[feat].add(v));
                }
            });
        }
    });
    Object.keys(globalCatMap).forEach(feat => {
        globalCatMap[feat] = Array.from(globalCatMap[feat]).sort();
    });

    window.saImpactPlotData = {};

    if (objNames.length > 0) {
        if (impactControls) {
            impactControls.innerHTML = `<div class="tweak-item" style="max-width: 400px;">
                <label>Select Objective to Inspect:</label>
                <select id="sa-impact-obj-select" style="width: 100%;">
                    ${plotOptions(objNames, obj => obj === 'global_success' ? '✨ Global Success Index' : obj)}
                </select>
            </div>`;
        }

        // Build plot configurations for all objectives
        objNames.forEach(obj => {
            const res = result.results[obj];
            if (!res || !res.importance) return;

            const imp           = res.importance;
            const sortedEntries = Object.entries(imp).sort((a, b) => a[1] - b[1]);
            const yFeats        = sortedEntries.map(e => e[0]);
            const xVals         = sortedEntries.map(e => e[1]);
            const hasShap       = res.shap_data && res.shap_data.features && res.shap_data.features.length > 0;

            const barData = [{
                x: xVals, y: yFeats, type: 'bar', orientation: 'h',
                marker: { color: obj === 'global_success' ? '#FFD700' : 'var(--accent-color, #3b82f6)' }
            }];

            const barLayout = {
                title: 'Feature Importance (%)',
                xaxis: { title: 'Importance (%)', range: [0, 100] },
                yaxis: { automargin: true },
                margin: { l: 120, b: 50, t: 30, r: 20 },
                showlegend: false, height: 400
            };

            let shapTraces = [];
            let shapLayout = null;

            if (hasShap) {
                const sd = res.shap_data;
                sd.features.forEach((feat, i) => {
                    const sVals = sd.shap_values[i];
                    const fVals = sd.feature_values[i];

                    let numericFVals = fVals.map(v => parseFloat(v));
                    let isCategorical = numericFVals.some(isNaN);
                    let colorArray, cmin, cmax, colorscale, reversescale;

                    if (isCategorical) {
                        const uniqueStr = globalCatMap[feat] || [...new Set(fVals)].sort();
                        colorArray   = fVals.map(v => uniqueStr.indexOf(v));
                        colorscale   = 'Portland'; reversescale = false;
                    } else {
                        colorArray  = numericFVals;
                        colorscale  = 'RdBu';
                        cmin        = Math.min(...colorArray);
                        cmax        = Math.max(...colorArray);
                        reversescale = true;
                    }

                    const yBase = yFeats.indexOf(feat);
                    shapTraces.push({
                        x: sVals,
                        y: sVals.map((_, pointIndex) => {
                            const deterministicJitter = ((pointIndex * 0.61803398875) % 1) - 0.5;
                            return yBase + deterministicJitter * 0.4;
                        }),
                        mode: 'markers', type: 'scatter',
                        marker: {
                            size: 7, opacity: 0.6, color: colorArray,
                            colorscale, cmin, cmax, reversescale,
                            line: { width: 0.5, color: '#fff' }
                        },
                        customdata: fVals,
                        hovertemplate: `<b>Value:</b> %{customdata}<br><b>Impact:</b> %{x:.3f}<extra></extra>`
                    });
                });

                const robustLimit = Number(sd.display_limit);
                const xAxis = {
                    title: 'SHAP Value (Impact)',
                    zeroline: true,
                    zerolinecolor: '#94a3b8'
                };
                if (Number.isFinite(robustLimit) && robustLimit > 0) {
                    xAxis.range = [-robustLimit, robustLimit];
                }
                const clippedPoints = Number(sd.display_clipped_points || 0);
                shapLayout = {
                    title: { text: 'SHAP Value Distribution' },
                    xaxis: xAxis,
                    yaxis: { showticklabels: false, range: [-0.5, yFeats.length - 0.5] },
                    // Leave room for the clipped-point note below the title.
                    margin: { l: 20, b: 50, t: clippedPoints > 0 ? 85 : 50, r: 20 },
                    showlegend: false,
                    height: 400,
                    annotations: clippedPoints > 0 ? [{
                        text: `${clippedPoints} extreme point${clippedPoints === 1 ? '' : 's'} outside display range; retained in CSV`,
                        xref: 'paper', yref: 'paper', x: 1, y: 1.03,
                        xanchor: 'right', showarrow: false,
                        font: { size: 10, color: '#64748b' }
                    }] : []
                };
            }

            window.saImpactPlotData[obj] = {
                obj,
                objDisplay: obj === 'global_success' ? 'Global Success Index' : obj,
                sortedEntries,
                hasShap,
                rawShapData: res.shap_data,
                barData,
                barLayout,
                shapTraces,
                shapLayout
            };
        });

        const renderActiveImpact = () => {
            const selectEl = document.getElementById('sa-impact-obj-select');
            const obj      = selectEl ? selectEl.value : objNames[0];
            const pObj     = window.saImpactPlotData[obj];
            if (!pObj) {
                purgeAllPlots(impactContainer);
                impactContainer.textContent = 'No feature importance data for this objective.';
                return;
            }

            purgeAllPlots(impactContainer);
            impactContainer.innerHTML = '';

            const container = document.createElement('div');
            container.className = 'impact-card';
            container.style.cssText = 'display: flex; flex-direction: column; gap: 15px; padding: 1.25rem; background: #f8fafc; border-radius: 12px; border: 1px solid #e2e8f0;';

            // Top Header Row with Title and Aligned CSV Export Buttons
            const headerRow = document.createElement('div');
            headerRow.style.cssText = 'width: 100%; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; border-bottom: 1px dashed #cbd5e1; padding-bottom: 0.75rem;';

            const titleDiv = document.createElement('h3');
            titleDiv.textContent = `Feature Impact: ${pObj.objDisplay}`;
            titleDiv.style.margin = '0';
            headerRow.appendChild(titleDiv);

            const btnGroup = document.createElement('div');
            btnGroup.style.cssText = 'display: flex; gap: 8px; align-items: center;';

            // Importance CSV Button
            const barCsvBtn = document.createElement('button');
            barCsvBtn.className = 'btn small';
            barCsvBtn.textContent = '⬇ Importance CSV';
            bindSACsv(barCsvBtn, () => downloadImportanceCsv(pObj, obj));
            btnGroup.appendChild(barCsvBtn);

            // SHAP CSV Button
            const shapCsvBtn = document.createElement('button');
            shapCsvBtn.className = 'btn small';
            shapCsvBtn.textContent = '⬇ SHAP CSV';
            bindSACsv(shapCsvBtn, pObj.hasShap
                ? () => downloadShapCsv(pObj, obj, document.getElementById('sa-shap-active'))
                : null);
            btnGroup.appendChild(shapCsvBtn);

            headerRow.appendChild(btnGroup);
            container.appendChild(headerRow);

            // Symmetrical Plot Row: Both bar and SHAP plots are direct peers
            const plotRow = document.createElement('div');
            plotRow.style.cssText = 'display: flex; flex-wrap: wrap; gap: 15px; width: 100%; align-items: stretch;';

            const barDiv = document.createElement('div');
            barDiv.id = `sa-bar-active`;
            barDiv.style.cssText = 'flex: 1; min-width: 350px; height: 400px;';
            plotRow.appendChild(barDiv);

            const shapDiv = document.createElement('div');
            shapDiv.id = `sa-shap-active`;
            shapDiv.style.cssText = 'flex: 1.3; min-width: 450px; height: 400px;';
            plotRow.appendChild(shapDiv);

            container.appendChild(plotRow);
            impactContainer.appendChild(container);

            Plotly.newPlot(barDiv.id, pObj.barData, pObj.barLayout, { responsive: true });

            if (pObj.hasShap) {
                Plotly.newPlot(shapDiv.id, pObj.shapTraces, pObj.shapLayout, { responsive: true });
            } else {
                shapDiv.innerHTML = '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:#94a3b8;font-style:italic;">No SHAP data available for this model.</div>';
            }
        };

        const selectEl = document.getElementById('sa-impact-obj-select');
        if (selectEl) selectEl.addEventListener('change', renderActiveImpact);
        renderActiveImpact();
    } else {
        impactContainer.innerHTML = '<p class="text-secondary"><i>No objectives available for feature impact analysis.</i></p>';
    }

    const getFittingSuggestion = (status) => {
        switch(status) {
            case 'Good':    return 'Reliable model for interpolation.';
            case 'Limited': return 'Moderate predictive power; use with caution.';
            case 'Poor':    return 'Low predictive power; consider removing irrelevant features or conducting more experiments to improve data coverage.';
            default:        return '';
        }
    };

    const ref = result.metadata?.score_reference;
    const refText = ref?.status === 'ready'
        ? 'The fixed reference uses ' + ref.baselineRowCount + ' complete experiments across all data. '
          + (result.extended_obj_names.includes('global_success')
              ? 'Global Success uses ' + result.metadata.complete_scored_rows + ' complete experiments in this analysis. ' : '')
          + 'New scores may fall below 0% or exceed 100%.'
        : ref?.reason || '';
    let relHtml = `
        <div style="margin-bottom: 10px; font-weight: 600; color: var(--accent-color);">
            Active Model: ${document.getElementById('sa-model-select').options[document.getElementById('sa-model-select').selectedIndex].text}
        </div>
        <div style="margin-bottom: 12px; font-size: 0.82rem; color: var(--text-secondary); background: var(--bg-secondary, #f8fafc); border-left: 3px solid var(--accent-color); padding: 8px 12px; border-radius: 4px;">
            ${escapeHtmlAttribute(refText)}<br>SA R² is the mean of five deterministic held-out validation splits on normalized success scores.
            It is intentionally stricter than TransBO's in-sample training-fit R², so the values should not be compared directly.
        </div>
        <table class="setup-table" style="width: 100%; border-collapse: collapse; margin-top: 10px;">
            <thead>
                <tr style="text-align: left; border-bottom: 2px solid var(--border-color);">
                    <th style="padding: 10px;">Objective</th>
                    <th style="padding: 10px;">Held-out R² <span title="Mean and variation across five deterministic held-out validation splits on normalized success scores." style="cursor:help; color:var(--text-secondary); font-size:0.85em;">ⓘ</span></th>
                    <th style="padding: 10px;">Status</th>
                    <th style="padding: 10px;">Suggestion</th>
                </tr>
            </thead>
            <tbody>`;

    objNames.forEach(obj => {
        const r          = result.results[obj];
        const statusClass = r.fit_flag.toLowerCase();
        const reliabilityDisplay = r.reliability === null || r.reliability === undefined
            ? 'N/A'
            : `${r.reliability}${Number.isFinite(r.reliability_std) ? ` ± ${r.reliability_std}` : ''}`;
        let nameDisplay   = `<b>${obj}</b>`;
        if (obj === 'global_success') nameDisplay = `<span style="color: var(--accent-color);">✨ <b>Global Success Index</b></span>`;
        if (obj === 'pareto_optimal') nameDisplay = `<i>Pareto Optimal Flag</i>`;

        relHtml += `
            <tr style="border-bottom: 1px solid var(--border-color);">
                <td style="padding: 10px;">${nameDisplay}</td>
                <td style="padding: 10px;">${reliabilityDisplay}</td>
                <td style="padding: 10px;"><span class="badge ${statusClass}">${r.fit_flag}</span></td>
                <td style="padding: 10px; font-size: 0.9rem; color: var(--text-secondary);">${getFittingSuggestion(r.fit_flag)}</td>
            </tr>`;
    });
    document.getElementById('sa-reliability-info').innerHTML = relHtml;

    document.getElementById('sa-cat-interactions-container').style.minHeight = '500px';

    const estDiv = document.getElementById('sa-estimator-inputs');
    estDiv.innerHTML = featCols.map(f => {
        const colIdx     = window.currentColumns.indexOf(f);
        const uniqueVals = [...new Set(window.currentData.map(r => r[colIdx]).filter(v => v !== null && v !== ''))];
        const isCat = result.cat_features?.includes(f) ?? uniqueVals.some(v => !isFinite(v));
        const name = escapeHtmlAttribute(f);
        if (!isCat) {
            return `<div class="tweak-item">
                <label>${name}</label>
                <input type="number" class="sa-est-input" data-col="${name}" step="any">
            </div>`;
        } else {
            const options = plotOptions(uniqueVals);
            return `<div class="tweak-item">
                <label>${name}</label>
                <select class="sa-est-input" data-col="${name}">${options}</select>
            </div>`;
        }
    }).join('');
}

export async function runEstimate() {
    const inputs  = {};
    document.querySelectorAll('.sa-est-input').forEach(el => {
        inputs[el.dataset.col] = el.type === 'number' && el.value !== '' ? el.valueAsNumber : el.value;
    });

    const featList = (window.saSelectedFeatures || saFeatureColumns())
        .map(name => ({ name, type: saFeatureConfig(name).type }));

    const objList = Array.from(document.querySelectorAll('#sa-objectives-list tr'))
        .filter(tr => tr.querySelector('.sa-o-include').checked)
        .map(tr => ({
            name:       tr.querySelector('.sa-o-type').dataset.col,
            type:       tr.querySelector('.sa-o-type').value,
            target:     tr.querySelector('.sa-o-target').value,
            importance: tr.querySelector('.sa-o-importance').value
        }));

    let objectiveConstraints;
    try {
        objectiveConstraints = window.collectObjectiveConstraints?.('sa') || [];
    } catch (error) {
        document.getElementById('sa-estimate-results').textContent = error.message;
        return;
    }

    const resultsElement = document.getElementById('sa-estimate-results');
    const estimateButton = document.getElementById('sa-estimate-btn');
    const estimateProgress = document.getElementById('sa-estimate-progress');
    const estimateStatus = document.getElementById('sa-estimate-status');
    const estimateBar = document.getElementById('sa-estimate-progress-bar');
    const estimateAbort = document.getElementById('sa-estimate-abort-btn');
    resultsElement.innerHTML = '<div style="color: var(--text-secondary); animation: pulse 1.5s infinite;"><i>Calculating predictions...</i></div>';

    const payload = {
        data: window.currentData,
        columns: window.currentColumns,
        features: featList,
        objectives: objList,
        inputs,
        model: document.getElementById('sa-model-select').value,
        params: {
            n_estimators: document.getElementById('sa-rf-trees').value,
            max_depth: document.getElementById('sa-rf-depth').value,
            mlp_layers: document.getElementById('sa-mlp-layers').value,
            mlp_iter: document.getElementById('sa-mlp-iter').value
        },
        tweaks: { objective_constraints: objectiveConstraints, score_reference: requestScoreReference(objList) }
    };

    const estimateController = new AbortController();
    if (estimateButton) estimateButton.disabled = true;
    if (estimateProgress) estimateProgress.classList.remove('hidden');
    if (estimateAbort) {
        estimateAbort.disabled = false;
        estimateAbort.onclick = () => estimateController.abort();
    }

    try {
        const completed = await submitAndPollJob('/sa_estimate_submit', payload, {
            signal: estimateController.signal,
            onProgress: (status, jobId) => {
                activeSAEstimateJobId = jobId;
                if (estimateStatus && status.phase) estimateStatus.textContent = status.phase;
                if (estimateBar && Number.isFinite(Number(status.percent))) {
                    estimateBar.style.width = `${Math.max(10, Math.min(98, Number(status.percent)))}%`;
                }
            }
        });
        const result = completed.result;

        let html = '<div style="margin-bottom: 15px; padding-bottom: 10px; border-bottom: 1px solid var(--border-color);">';
        html += `<b>Global Success Score: <span style="font-size: 1.2rem; color: var(--accent-color);">${formatSuccess(result.global_success)}</span></b></div>`;
        html += '<b>Predictions:</b><br>';
        const violationMap = new Map((result.violations || []).map(item => [item.objective, item]));
        for (const obj in result.predictions) {
            const val  = result.predictions[obj] ?? 'Unavailable';
            const err  = result.std_errors ? result.std_errors[obj] : null;
            const succ = result.success_scores[obj];
            const violation = violationMap.get(obj);
            const violationBadge = violation
                ? `<span title="Predicted ${violation.predicted ?? 'N/A'} violates ${violation.operator} ${violation.limit}" style="display:inline-block;margin-left:6px;color:#b91c1c;font-weight:700;">🚫 Violated: ${violation.operator} ${violation.limit}</span>`
                : '';
            const errBadge = (err !== null && err !== undefined) ? `<span style="font-size: 0.85rem; color: var(--text-secondary); margin-left: 4px;">(&plusmn; ${err})</span>` : '';
            html += `<div style="display: flex; justify-content: space-between; align-items: center; margin: 4px 0;">
                        <span><b>${obj}:</b> ${val}${errBadge}${violationBadge}</span>
                        <span style="color: ${!Number.isFinite(succ) ? 'var(--text-secondary)' : succ > 80 ? '#22c55e' : (succ > 50 ? '#f59e0b' : '#ef4444')}">Success: ${formatSuccess(succ)}</span>
                     </div>`;
        }
        resultsElement.innerHTML = html;
    } catch(err) {
        if (err.name === 'AbortError') {
            resultsElement.innerHTML = '<span style="color:var(--text-secondary)">Estimation cancelled.</span>';
        } else {
            resultsElement.innerHTML = `<span style="color:red">Request failed: ${err.message}</span>`;
            console.error(err);
        }
    } finally {
        if (estimateController.signal.aborted) {
            await cancelBackgroundJob(activeSAEstimateJobId);
        }
        activeSAEstimateJobId = null;
        if (estimateButton) estimateButton.disabled = false;
        if (estimateProgress) estimateProgress.classList.add('hidden');
        if (estimateAbort) estimateAbort.disabled = true;
    }
}

function initializeSAReport({ correlation, catInteractions, parcoords, impact, objectives, selected }) {
    const byId = id => document.getElementById(id);
    const plotly = window.Plotly;
    if (!plotly) byId('plotly-unavailable').style.display = 'block';

    function populate(id, keys, initial, label = key => key) {
        const select = byId(id);
        for (const key of keys) select.add(new Option(label(key), key));
        if (keys.includes(initial)) select.value = initial;
        return select;
    }

    if (correlation) {
        byId('num-corr-section').style.display = 'block';
        plotly?.newPlot('sa-num-corr', correlation.data, correlation.layout, { responsive: true });
        bindSACsv(byId('report-corr-csv'), () => downloadCorrelationCsv(correlation.data[0]));
    }

    const pairs = Object.keys(catInteractions);
    if (pairs.length) {
        byId('cat-section').style.display = 'block';
        const pairSelect = populate('report-cat-pair', pairs, selected.pair);
        const objectiveSelect = populate('report-cat-obj', objectives, selected.catObjective);
        const graph = byId('sa-cat-interactions-container');
        function updateCatPlot() {
            const pair = pairSelect.value;
            const objective = objectiveSelect.value;
            const data = catInteractions[pair]?.[objective];
            bindSACsv(byId('report-cat-csv'), data ? () => downloadInteractionCsv(data, pair, objective) : null);
            if (!data) {
                plotly?.purge(graph);
                graph.textContent = 'No data for this combination.';
                return;
            }
            const [row, col] = pair.split(' vs ');
            const trace = { z: data.z, x: data.x, y: data.y, type: 'heatmap', colorscale: 'RdBu', colorbar: { ticksuffix: '%' }, hoverongaps: false };
            const layout = {
                title: 'Best success (%) for ' + objective,
                xaxis: { title: col, automargin: true }, yaxis: { title: row, automargin: true },
                margin: { l: 150, b: 80, t: 50, r: 50 }, height: 500
            };
            plotly?.newPlot(graph, [trace], layout, { responsive: true });
        }
        pairSelect.onchange = objectiveSelect.onchange = updateCatPlot;
        updateCatPlot();
    }

    const pcKeys = Object.keys(parcoords);
    if (pcKeys.length) {
        byId('parcoords-section').style.display = 'block';
        const select = populate('report-parcoords-obj', pcKeys, selected.pcObjective);
        const graph = byId('sa-report-parcoords');
        function updatePCPlot() {
            const objective = select.value;
            const plot = parcoords[objective];
            if (graph.data) plotly?.purge(graph);
            plotly?.newPlot(graph, plot.data, plot.layout, { responsive: true });
            bindSACsv(byId('report-pc-csv'),
                () => downloadParcoordsCsv(graph.data?.[0] ?? plot.data[0], objective));
        }
        select.onchange = updatePCPlot;
        updatePCPlot();
    }

    const impactKeys = Object.keys(impact);
    if (impactKeys.length) {
        byId('impact-section').style.display = 'block';
        const select = populate('report-impact-obj', impactKeys, selected.impactObjective, key => impact[key].objDisplay);
        const bar = byId('report-impact-bar');
        const shap = byId('report-impact-shap');
        function updateImpactPlot() {
            const objective = select.value;
            const plot = impact[objective];
            byId('report-impact-heading').textContent = 'Feature Impact: ' + plot.objDisplay;
            if (bar.data) plotly?.purge(bar);
            if (shap.data) plotly?.purge(shap);
            shap.textContent = '';
            plotly?.newPlot(bar, plot.barData, plot.barLayout, { responsive: true });
            if (plot.hasShap) {
                plotly?.newPlot(shap, plot.shapTraces, plot.shapLayout, { responsive: true });
            } else {
                shap.textContent = 'No SHAP data available for this model.';
            }
            bindSACsv(byId('report-importance-csv'), () => downloadImportanceCsv(plot, objective));
            bindSACsv(byId('report-shap-csv'), plot.hasShap ? () => downloadShapCsv(plot, objective, shap) : null);
        }
        select.onchange = updateImpactPlot;
        updateImpactPlot();
    }
}

export async function exportSAReport() {
    const overlay = document.getElementById('loading-overlay');
    document.getElementById('loading-text').textContent = "Generating Dynamic Report...";
    overlay.classList.remove('hidden');

    try {
        const timestamp   = new Date().toLocaleString();
        const activeModel = document.getElementById('sa-model-select').options[document.getElementById('sa-model-select').selectedIndex].text;

        const graph = document.getElementById('sa-num-corr');
        const selected = {
            pair: document.getElementById('sa-cat-pair-select')?.value,
            catObjective: document.getElementById('sa-cat-obj-select')?.value,
            pcObjective: document.getElementById('sa-parcoords-obj-select')?.value,
            impactObjective: document.getElementById('sa-impact-obj-select')?.value
        };
        const parcoords = { ...window.saParcoordsPlotData };
        const pcTrace = document.getElementById('sa-parcoords-container')?.data?.[0];
        if (pcTrace && parcoords[selected.pcObjective]) {
            parcoords[selected.pcObjective] = { ...parcoords[selected.pcObjective], data: [pcTrace] };
        }
        const impact = { ...window.saImpactPlotData };
        const shapRange = document.getElementById('sa-shap-active')?._fullLayout?.xaxis?.range;
        const activeImpact = impact[selected.impactObjective];
        if (activeImpact?.hasShap && shapRange) {
            impact[selected.impactObjective] = {
                ...activeImpact, shapLayout: { ...activeImpact.shapLayout,
                    xaxis: { ...activeImpact.shapLayout.xaxis, range: shapRange, autorange: false } }
            };
        }
        const state = {
            selected, parcoords, impact,
            correlation: window.lastSAResult?.num_features?.length && graph?.data?.length
                ? { data: graph.data, layout: graph.layout } : null,
            catInteractions: window.lastSAResult?.cat_interactions ?? {},
            objectives: window.lastSAResult?.extended_obj_names ?? []
        };
        const reliabilityHtml = document.getElementById('sa-reliability-info').innerHTML;
        const scriptJson = value => JSON.stringify(value).replace(/</g, '\\u003c');

        let reportHtml = `
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>EDOS Analysis Report - ${timestamp}</title>
    <script src="https://cdn.plot.ly/plotly-2.24.1.min.js"><\/script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Inter', sans-serif; color: #1e293b; background: #f8fafc; max-width: 1200px; margin: 40px auto; line-height: 1.6; padding: 0 20px; }
        .card { background: white; border-radius: 12px; border: 1px solid #e2e8f0; padding: 25px; margin-bottom: 30px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
        .header { border-bottom: 2px solid #3b82f6; padding-bottom: 20px; margin-bottom: 40px; display: flex; justify-content: space-between; align-items: flex-end; }
        h1 { color: #0f172a; margin: 0; font-size: 2.2rem; }
        .meta { color: #64748b; font-size: 0.95rem; text-align: right; }
        h2 { color: #1e293b; margin-top: 0; border-left: 5px solid #3b82f6; padding-left: 15px; margin-bottom: 20px; }
        table { width: 100%; border-collapse: collapse; margin-top: 10px; }
        th { background: #f1f5f9; text-align: left; padding: 12px; border: 1px solid #e2e8f0; font-weight: 600; }
        td { padding: 12px; border: 1px solid #e2e8f0; }
        .badge { padding: 4px 10px; border-radius: 6px; font-size: 0.75rem; font-weight: 700; text-transform: uppercase; }
        .good { background: #dcfce7; color: #166534; }
        .limited { background: #fef9c3; color: #854d0e; }
        .poor { background: #fee2e2; color: #991b1b; }
        .impact-group { display: flex; flex-wrap: wrap; gap: 20px; }
        .plot-box { flex: 1; min-width: 450px; height: 450px; }
        .full-plot { width: 100%; height: 500px; }
        .controls { display: flex; gap: 15px; margin-bottom: 20px; background: #f8fafc; padding: 15px; border-radius: 8px; border: 1px solid #e2e8f0; }
        .tweak-item { flex: 1; display: flex; flex-direction: column; gap: 5px; }
        button { padding: 6px 12px; margin-bottom: 12px; cursor: pointer; }
        select { padding: 8px; border-radius: 6px; border: 1px solid #cbd5e1; background: white; font-family: inherit; }
    </style>
</head>
<body>
    <div class="header">
        <div>
            <h1>EDOS Analysis Report</h1>
            <p style="margin: 5px 0 0 0; color: #64748b;">Statistical Analysis Model Results</p>
        </div>
        <div class="meta">
            <b>Model:</b> ${activeModel}<br>
            <b>Date:</b> ${timestamp}
        </div>
    </div>

    <div class="card">
        <h2>Model Reliability &amp; Validation</h2>
        ${reliabilityHtml}
    </div>

    <div class="card" id="num-corr-section" style="display:none;">
        <h2>Numerical Correlation Matrix</h2>
        <button type="button" id="report-corr-csv" disabled>Download CSV</button>
        <div id="sa-num-corr" class="full-plot"></div>
    </div>

    <div class="card" id="cat-section" style="display:none;">
        <h2>Categorical Interaction Analysis</h2>
        <button type="button" id="report-cat-csv" disabled>Download CSV</button>
        <div class="controls">
            <div class="tweak-item">
                <label>Select Pair:</label>
                <select id="report-cat-pair"></select>
            </div>
            <div class="tweak-item">
                <label>Select Objective:</label>
                <select id="report-cat-obj"></select>
            </div>
        </div>
        <div id="sa-cat-interactions-container" class="full-plot"></div>
    </div>

    <div class="card" id="parcoords-section" style="display:none;">
        <h2>Parallel Coordinates Analysis</h2>
        <button type="button" id="report-pc-csv" disabled>Download CSV</button>
        <div class="controls">
            <div class="tweak-item">
                <label>Select Objective to Color By:</label>
                <select id="report-parcoords-obj"></select>
            </div>
        </div>
        <div id="sa-report-parcoords" class="full-plot"></div>
    </div>

    <div class="card" id="impact-section" style="display:none;">
        <h2>Feature Impact Analysis</h2>
        <button type="button" id="report-importance-csv" disabled>Importance CSV</button>
        <button type="button" id="report-shap-csv" disabled>SHAP CSV</button>
        <div class="controls">
            <div class="tweak-item">
                <label for="report-impact-obj">Select Objective:</label>
                <select id="report-impact-obj"></select>
            </div>
        </div>
        <h3 id="report-impact-heading"></h3>
        <div class="impact-group">
            <div id="report-impact-bar" class="plot-box"></div>
            <div id="report-impact-shap" class="plot-box"></div>
        </div>
    </div>
    <div class="card" id="plotly-unavailable" style="display:none;">
        The CSV downloads work offline. To display the plots, open this report with an internet connection.
    </div>

    <script>
        ${[exportCsvRows, _downloadCSV, bindSACsv, downloadCorrelationCsv, downloadInteractionCsv,
            downloadParcoordsCsv, downloadImportanceCsv, downloadShapCsv, initializeSAReport].join('\n')}
        initializeSAReport(${scriptJson(state)});
    <\/script>
</body>
</html>`;

        const blob = new Blob([reportHtml], { type: 'text/html' });
        const url  = URL.createObjectURL(blob);
        const a    = document.createElement('a');
        a.href     = url;
        a.download = `EDOS_Report_${new Date().toISOString().slice(0,10)}.html`;
        a.click();

    } catch (err) {
        alert("Dynamic report generation failed: " + err.message);
        console.error(err);
    } finally {
        overlay.classList.add('hidden');
    }
}

window.syncSAFeatureConfig = (col, field) => {
    const tr = document.querySelector(`.sa-f-type[data-col="${CSS.escape(col)}"]`)?.closest('tr');
    if (!tr) return;
    const cfg = (window.saFeatureConfigs[col] ??= {});
    if (field === 'type'    || !field) cfg.type     = tr.querySelector('.sa-f-type').value;
    if (field === 'include' || !field) cfg.included = tr.querySelector('.sa-f-include').checked;
};

// Bind to window for inline calls
window.syncSAFeatureConfig = window.syncSAFeatureConfig;
