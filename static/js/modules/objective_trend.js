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

/**
 * Plot measured values and an independent incumbent for each included objective.
 * Target incumbents stay in the original units: distance determines the winner,
 * while the line shows that winner's actual measurement. Ties keep the first row.
 */
export function buildObjectiveTrendTraces(columns, data, roles, configs = {}) {
    const objectives = columns.filter(column => roles[column] === 'objective'
        && configs[column]?.included !== false);
    return objectives.flatMap((column, objectiveIndex) => {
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

        const color = OBJECTIVE_COLORS[objectiveIndex % OBJECTIVE_COLORS.length];
        const isLarge = x.length > 1000;
        const traces = [{
            x, y: observed, name: column, legendgroup: column,
            meta: { objective: column, kind: 'observed', optimizationType: type },
            mode: isLarge ? 'lines' : 'lines+markers',
            line: { color, width: isLarge ? 2 : 3 },
            marker: { color, ...(isLarge ? {} : { size: 6 }) }
        }];
        if (canCompare) {
            const goal = type === 'target' ? `closest to target ${target}` : type;
            traces.push({
                x, y: best, name: `${column} — best so far (${goal})`, legendgroup: column,
                meta: { objective: column, kind: 'best-so-far', optimizationType: type },
                mode: 'lines', line: { color, width: 2, dash: 'dash', shape: 'hv' },
                customdata: bestRows,
                hovertemplate: 'Row: %{x}<br>Best value: %{y}<br>Observed at row: %{customdata[0]}'
                    + (type === 'target' ? `<br>Distance to target ${target}: %{customdata[1]}` : '')
                    + '<extra>%{fullData.name}</extra>'
            });
        }
        return traces;
    });
}
