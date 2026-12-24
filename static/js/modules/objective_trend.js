// Shared by BO and TransBO so the displayed history follows the same goals.
const OBJECTIVE_COLORS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
];

function finiteValue(raw) {
    if (typeof raw !== 'number' && typeof raw !== 'string') return null;
    if (typeof raw === 'string' && raw.trim() === '') return null;
    const value = Number(raw);
    return Number.isFinite(value) ? value : null;
}

export function getTrendObjectives(columns, roles, configs = {}) {
    return columns.filter(name => roles[name] === 'objective' && configs[name]?.included !== false)
        .map(name => {
            const config = configs[name] || {};
            const type = config.type || 'maximize';
            const importance = config.importance === undefined || config.importance === null
                ? 100 : finiteValue(config.importance) ?? 0;
            return {
                name, type,
                target: type === 'target' ? finiteValue(config.target) : null,
                importance: Math.max(0, importance)
            };
        });
}

function selectedRows(rowIndices) {
    return rowIndices === undefined || rowIndices === null ? null : new Set(rowIndices);
}

function objectiveUtility(value, objective) {
    if (objective.type === 'minimize') return -value;
    if (objective.type === 'target') return -Math.abs(value - objective.target);
    return value;
}

function completeValues(row, indices) {
    const values = indices.map(index => finiteValue(row[index]));
    return values.every(value => value !== null) ? values : null;
}

// The reference survives weight changes; its bounds depend only on goals.
export function globalSuccessReferenceKey(columns, roles, configs = {}) {
    return JSON.stringify(getTrendObjectives(columns, roles, configs)
        .map(({ name, type, target }) => ({ name, type, target })));
}

/** Capture once for the loaded dataset/goals, before applying a display scope. */
export function createGlobalSuccessReference(columns, data, roles, configs = {}) {
    const objectives = getTrendObjectives(columns, roles, configs);
    const signature = globalSuccessReferenceKey(columns, roles, configs);
    const pending = (reason, baselineRowCount = 0) => ({
        status: 'pending', reason, baselineRowCount, signature, objectives: []
    });
    if (!objectives.length) return pending('Include an objective to calculate Global Success.');
    const invalidGoals = objectives.filter(objective => !['maximize', 'minimize', 'target'].includes(objective.type)
        || (objective.type === 'target' && objective.target === null));
    if (invalidGoals.length) {
        return pending(`Set a valid goal and target for: ${invalidGoals.map(objective => objective.name).join(', ')}.`);
    }

    const indices = objectives.map(objective => columns.indexOf(objective.name));
    const bounds = objectives.map(() => ({ worst: Infinity, best: -Infinity }));
    let baselineRowCount = 0;
    for (const row of data) {
        const values = completeValues(row, indices);
        if (!values) continue;
        const utilities = values.map((value, index) => objectiveUtility(value, objectives[index]));
        if (!utilities.every(Number.isFinite)) continue;
        baselineRowCount++;
        utilities.forEach((utility, index) => {
            bounds[index].worst = Math.min(bounds[index].worst, utility);
            bounds[index].best = Math.max(bounds[index].best, utility);
        });
    }
    if (baselineRowCount === 0) {
        return pending('Global Success needs complete numeric measurements for every included objective.');
    }
    const referenceObjectives = objectives.map((objective, index) => {
        const { worst } = bounds[index];
        const best = objective.type === 'target' ? 0 : bounds[index].best;
        return { ...objective, worst, best, span: best - worst };
    });
    const noRange = referenceObjectives.filter(objective => !Number.isFinite(objective.span) || objective.span <= 0);
    if (noRange.length) {
        return pending(`Global Success needs a nonzero reference range for: ${noRange.map(objective => objective.name).join(', ')}.`, baselineRowCount);
    }
    return { status: 'ready', reason: '', baselineRowCount, signature, objectives: referenceObjectives };
}

// One reference per loaded dataset and set of objective goals. Retain bounds
// on row additions, scope switches and importance changes, including in Auto.
let sharedReference = null;

export function clearScoreReference() {
    sharedReference = null;
}

function objectiveSetup(objectives) {
    return {
        roles: Object.fromEntries(objectives.map(o => [o.name, 'objective'])),
        configs: Object.fromEntries(objectives.map(o => [o.name, o]))
    };
}

export function scoreReference(dataset, columns, objectives) {
    const { roles, configs } = objectiveSetup(objectives);
    const key = globalSuccessReferenceKey(columns, roles, configs);
    if (sharedReference?.signature !== key || sharedReference.status !== 'ready') {
        sharedReference = createGlobalSuccessReference(columns, dataset, roles, configs);
    }
    return sharedReference;
}

// Send only the frozen bounds. Importance always comes from the live setup.
export function requestScoreReference(objectives, win = window) {
    const ref = scoreReference(win.currentData, win.currentColumns, objectives);
    if (ref.status !== 'ready') return null;
    return {
        status: 'ready', baselineRowCount: ref.baselineRowCount,
        objectives: objectives.map(({ name }) => {
            const { type, target, worst, best } = ref.objectives.find(o => o.name === name);
            return { name, type, target, worst, best };
        })
    };
}

export function formatSuccess(value) {
    return Number.isFinite(value) ? value.toFixed(2) + '%' : 'Unavailable';
}

// The same fractional score drives the trend and Auto's stopping decisions.
export function globalScorer(columns, selected, reference) {
    const { roles, configs } = objectiveSetup(selected);
    if (reference?.status !== 'ready'
        || reference.signature !== globalSuccessReferenceKey(columns, roles, configs)) return null;
    const objectives = getTrendObjectives(columns, roles, configs);
    if (!objectives.length || reference.objectives.length !== objectives.length) return null;
    const references = objectives.map(objective => reference.objectives.find(entry => entry.name === objective.name));
    if (references.some(entry => !entry || !Number.isFinite(entry.worst)
        || !Number.isFinite(entry.span) || entry.span <= 0)) return null;
    const indices = objectives.map(objective => columns.indexOf(objective.name));
    // Scale before summing to prevent overflow from otherwise finite weights.
    const largestWeight = Math.max(...objectives.map(objective => objective.importance));
    const weights = largestWeight > 0
        ? objectives.map(objective => objective.importance / largestWeight)
        : objectives.map(() => 1);
    const totalWeight = weights.reduce((sum, weight) => sum + weight, 0);
    return row => {
        const values = completeValues(row, indices);
        if (!values) return null;
        let score = 0;
        for (let index = 0; index < objectives.length; index++) {
            const utility = objectiveUtility(values[index], objectives[index]);
            score += ((utility - references[index].worst) / references[index].span)
                * weights[index] / totalWeight;
        }
        return Number.isFinite(score) ? score : null;
    };
}

export function buildGlobalSuccessTrendTraces(columns, data, roles, configs, reference, { rowIndices } = {}) {
    const scoreRow = globalScorer(columns, getTrendObjectives(columns, roles, configs), reference);
    if (!scoreRow) return [];
    const selected = selectedRows(rowIndices);
    const x = [], scores = [], best = [], observedRows = [], bestRows = [];
    let incumbent = -Infinity;
    let incumbentRow = null;
    data.forEach((row, rowIndex) => {
        if (selected && !selected.has(rowIndex)) return;
        const fraction = scoreRow(row);
        if (fraction === null) return;
        const score = fraction * 100;
        if (!Number.isFinite(score)) return;
        x.push(rowIndex + 1);
        scores.push(score);
        observedRows.push([rowIndex + 1]);
        if (score > incumbent) {
            incumbent = score;
            incumbentRow = rowIndex + 1;
        }
        best.push(incumbent);
        bestRows.push([incumbentRow]);
    });
    if (!x.length) return [];
    const color = '#7c3aed';
    return [{
        x, y: scores, name: 'Global Success', legendgroup: '__global_success__',
        meta: { objective: '__global_success__', kind: 'observed', optimizationType: 'maximize' },
        mode: 'markers', marker: { color, size: x.length > 1000 ? 4 : 6 }, customdata: observedRows,
        hovertemplate: 'Row: %{x}<br>Global Success: %{y:.2f}%<extra>%{fullData.name}</extra>'
    }, {
        x, y: best, name: 'Best Global Success so far', legendgroup: '__global_success__',
        meta: { objective: '__global_success__', kind: 'best-so-far', optimizationType: 'maximize' },
        mode: 'lines', line: { color, width: 2, dash: 'solid', shape: 'hv' }, customdata: bestRows,
        hovertemplate: 'Row: %{x}<br>Best Global Success: %{y:.2f}%<br>Observed at row: %{customdata[0]}'
            + '<extra>%{fullData.name}</extra>'
    }];
}

/**
 * Plot measured values and an independent incumbent for each included objective.
 * Target incumbents stay in the original units: distance determines the winner,
 * while the line shows that winner's actual measurement. Ties keep the first row.
 */
export function buildObjectiveTrendTraces(columns, data, roles, configs = {}, { rowIndices, objectiveNames } = {}) {
    const selected = selectedRows(rowIndices);
    const selectedObjectives = objectiveNames === undefined || objectiveNames === null ? null : new Set(objectiveNames);
    const allObjectives = getTrendObjectives(columns, roles, configs).map(objective => objective.name);
    const objectives = allObjectives.filter(name => !selectedObjectives || selectedObjectives.has(name));
    return objectives.flatMap(column => {
        const config = configs[column] || {};
        const type = config.type || 'maximize';
        const target = finiteValue(config.target);
        const canCompare = type === 'maximize' || type === 'minimize'
            || (type === 'target' && target !== null);
        const columnIndex = columns.indexOf(column);
        const x = [], observed = [], best = [], bestRows = [];
        let incumbent = null;
        let incumbentRow = null;

        data.forEach((row, index) => {
            if (selected && !selected.has(index)) return;
            const value = finiteValue(row[columnIndex]);
            if (value === null) return;
            x.push(index + 1);
            observed.push(value);
            if (!canCompare) return;

            const improves = incumbent === null
                || (type === 'maximize' && value > incumbent)
                || (type === 'minimize' && value < incumbent)
                || (type === 'target' && Math.abs(value - target) < Math.abs(incumbent - target));
            if (improves) {
                incumbent = value;
                incumbentRow = index + 1;
            }
            best.push(incumbent);
            bestRows.push([incumbentRow, type === 'target' ? Math.abs(incumbent - target) : null]);
        });
        if (x.length === 0) return [];

        const color = OBJECTIVE_COLORS[allObjectives.indexOf(column) % OBJECTIVE_COLORS.length];
        const traces = [{
            x, y: observed, name: column, legendgroup: column,
            meta: { objective: column, kind: 'observed', optimizationType: type },
            mode: 'markers',
            marker: { color, size: x.length > 1000 ? 4 : 6 }
        }];
        if (canCompare) {
            const goal = type === 'target' ? `closest to target ${target}` : type;
            traces.push({
                x, y: best, name: `${column} — best so far (${goal})`, legendgroup: column,
                meta: { objective: column, kind: 'best-so-far', optimizationType: type },
                mode: 'lines', line: { color, width: 2, dash: 'solid', shape: 'hv' },
                customdata: bestRows,
                hovertemplate: 'Row: %{x}<br>Best value: %{y}<br>Observed at row: %{customdata[0]}'
                    + (type === 'target' ? `<br>Distance to target ${target}: %{customdata[1]}` : '')
                    + '<extra>%{fullData.name}</extra>'
            });
        }
        return traces;
    });
}
