/** Ordered Auto proposal rows and stable, measured-result scoring. */

import { globalScorer, formatSuccess } from './objective_trend.js';

export function newCampaignId() {
    return globalThis.crypto?.randomUUID?.()
        || `cedos-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function buildProposalRows(columns, featureNames, suggestions, priorDefaults = {}) {
    if (!Array.isArray(suggestions) || !suggestions.length) {
        throw new Error('No experimental conditions were suggested.');
    }
    if (!Array.isArray(columns) || !columns.length || !featureNames.length) {
        throw new Error('The proposal has no dataset schema or selected features.');
    }
    for (const name of featureNames) {
        if (!columns.includes(name)) throw new Error(`Feature ${name} is absent from the dataset.`);
    }
    for (const name of Object.keys(priorDefaults)) {
        if (!columns.includes(name)) throw new Error(`Prior ${name} is absent from the dataset.`);
    }
    const rows = suggestions.map(suggestion => {
        if (!suggestion || typeof suggestion !== 'object' || Array.isArray(suggestion)) {
            throw new Error('An optimizer suggestion is invalid.');
        }
        const features = {};
        for (const name of featureNames) {
            const featureValue = suggestion[name];
            if (featureValue === undefined || featureValue === null
                || String(featureValue).trim() === '') {
                throw new Error(`A suggestion has no value for ${name}.`);
            }
            features[name] = featureValue;
        }
        const datasetRow = columns.map(name => {
            if (Object.hasOwn(features, name)) return features[name];
            if (Object.hasOwn(priorDefaults, name)) return priorDefaults[name];
            return '';
        });
        return {
            features,
            datasetRow,
            proposalRow: Object.fromEntries(columns.map((name, i) => [name, datasetRow[i]]))
        };
    });
    return rows;
}

export function mergeProposalResults(
    payload, pending, dataset, columns, objectiveNames, priorDefaults = {}
) {
    if (!pending) {
        throw new Error('No pending proposal is waiting for hardware results.');
    }
    if (!Array.isArray(payload) && (payload?.campaign_id !== pending.campaign_id
        || payload?.proposal_id !== pending.proposal_id)) {
        throw new Error('Received measurements for a different batch.');
    }
    const measuredRows = Array.isArray(payload) ? payload : payload?.rows;
    if (!Array.isArray(measuredRows)) {
        throw new Error('The hardware results payload is not a list of rows.');
    }
    if (measuredRows.length !== pending.rows.length) {
        const error = new Error(
            `Mismatch: Received ${measuredRows.length} objective results from IMEX, ` +
            `but expected ${pending.rows.length} (pending features waiting for results). Stopping cycle.`
        );
        error.code = 'RESULT_ROW_MISMATCH';
        throw error;
    }
    const assignments = [];
    measuredRows.forEach((measured, rowIdx) => {
        const target = pending.rows[rowIdx];
        if (!target || !dataset.includes(target.datasetRow)) {
            throw new Error('The pending dataset changed before its hardware results arrived.');
        }
        if (!measured || Array.isArray(measured) || typeof measured !== 'object') {
            throw new Error('Each measurement must be a row of objective values.');
        }
        for (const [name, expected] of Object.entries({ ...target.features, ...priorDefaults })) {
            if (!Object.hasOwn(measured, name)) continue;
            const value = String(measured[name] ?? '').trim();
            const matches = typeof expected === 'number'
                ? value !== '' && Number(value) === expected : value === String(expected).trim();
            if (!matches) throw new Error(`Check experiment ${rowIdx + 1}: ${name} differs from the proposal.`);
        }
        for (const name of objectiveNames) {
            const index = columns.indexOf(name);
            if (index < 0 || !Object.hasOwn(measured, name)) {
                throw new Error(`Missing objective column '${name}'.`);
            }
            const raw = measured[name];
            const trimmed = typeof raw === 'string' ? raw.trim() : raw;
            const blank = trimmed === '' || trimmed === null;
            if (!blank && (!['string', 'number'].includes(typeof trimmed) || !Number.isFinite(Number(trimmed)))) {
                throw new Error(`Invalid measurement for '${name}' in experiment ${rowIdx + 1}.`);
            }
            assignments.push([target.datasetRow, index, blank ? '' : Number(trimmed)]);
        }
    });
    for (const [row, index, value] of assignments) row[index] = value;
    return measuredRows.length;
}

export function removePendingProposalRows(dataset, pending) {
    if (!Array.isArray(dataset) || !pending?.rows) return dataset;
    const ownedRows = new Set(pending.rows.map(row => row.datasetRow));
    const objIndices = (pending.objectiveNames || [])
        .map(name => (pending.columns || []).indexOf(name))
        .filter(index => index >= 0);
    if (!objIndices.length) return dataset.filter(row => !ownedRows.has(row));
    return dataset.filter(row => {
        if (!ownedRows.has(row)) return true;
        return !objIndices.every(colIdx => String(row[colIdx] ?? '').trim() === '');
    });
}

export function bestMeasuredScore(dataset, columns, objectives, reference) {
    const empty = { score: null, display: '—', label: 'Best Result' };
    if (!objectives.length) return empty;
    // A single directional objective is displayed in its experimental units.
    if (objectives.length === 1 && objectives[0].type !== 'target') {
        const obj = objectives[0], index = columns.indexOf(obj.name);
        const sign = obj.type === 'minimize' ? -1 : 1;
        let best = -Infinity, bestRow = null;
        for (const row of dataset) {
            const raw = row[index];
            if (raw == null || typeof raw === 'boolean' || String(raw).trim() === '') continue;
            const value = Number(raw);
            if (Number.isFinite(value) && sign * value > best) {
                best = sign * value;
                bestRow = row;
            }
        }
        if (!bestRow) return empty;
        return {
            ...empty, score: best, display: (sign * best).toFixed(3), measurement: sign * best,
            referenceScore: globalScorer(columns, objectives, reference)?.(bestRow) ?? null
        };
    }
    const scoreRow = globalScorer(columns, objectives, reference);
    const label = objectives.length === 1 ? 'Best target match' : 'Best Global Success';
    let best = null;
    if (scoreRow) {
        for (const row of dataset) {
            const score = scoreRow(row);
            if (score !== null && (best === null || score > best)) best = score;
        }
    }
    return { label, score: best, display: best === null ? '—' : formatSuccess(best * 100) };
}

/** Snapshot measured progress for both the on-screen log and Save Log. */
export function autoProgressEntry(stage, objectives, overall, batch = null) {
    const single = objectives.length === 1 ? objectives[0] : null;
    const directional = single && single.type !== 'target';
    const metric = !single ? 'Global Success' : directional
        ? `${single.name} (${single.type}, reference %)` : `${single.name} match to target ${single.target}`;
    const describe = result => {
        if (result.score === null) return 'unavailable';
        if (!directional) return result.display;
        const percent = result.referenceScore === null
            ? 'reference pending' : formatSuccess(result.referenceScore * 100);
        // Preserve small or precise measurements that the dashboard rounds.
        const value = Number(result.display) === result.measurement ? result.display : result.measurement;
        return `${value} (${percent})`;
    };
    const parts = [stage, metric];
    if (batch) parts.push(`Batch best ${describe(batch)}`);
    parts.push(`Best so far ${describe(overall)}`);
    return parts.join(' | ');
}

/** Called once after each identified, fully merged optimizer batch. */
export function evaluateMeasuredStop(campaign, measuredScore, now = Date.now(), scorable = true) {
    const condition = campaign.stopCondition;
    campaign.completedIterations += 1;
    const improved = measuredScore !== null &&
        (campaign.bestScore === null || measuredScore > campaign.bestScore + 1e-6);
    if (improved) {
        campaign.bestScore = measuredScore;
        campaign.noImprovementCount = 0;
    } else if (scorable && measuredScore !== null) {
        campaign.noImprovementCount += 1;
    }
    const limit = Number(condition.value);
    if (condition.type === 'iterations') return campaign.completedIterations >= limit;
    if (condition.type === 'improvement') return campaign.noImprovementCount >= limit;
    if (condition.type === 'target') return measuredScore !== null && measuredScore * 100 >= limit;
    if (condition.type === 'time') return (now - campaign.optimizerStartTime) / 60000 >= limit;
    return false;
}
