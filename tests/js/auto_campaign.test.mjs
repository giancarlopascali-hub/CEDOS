import test from 'node:test';
import {
    scoreReference, clearScoreReference, requestScoreReference, buildGlobalSuccessTrendTraces
} from '../../static/js/modules/objective_trend.js';

test.beforeEach(clearScoreReference);

test('Auto and both trend scopes share a fixed reference with the estimator and SA requests', () => {
    const columns = ['yield', 'cost', 'pH'];
    const objectives = [
        { name: 'yield', type: 'maximize', importance: 50 },
        { name: 'cost', type: 'minimize', importance: 30 },
        { name: 'pH', type: 'target', target: '0', importance: 20 }
    ];
    const rows = [[0.2, 0.5, -0.4], [0.4, 0.3, 0.1], [20, -8, '']];
    const ref = scoreReference(rows, columns, objectives);
    const win = { currentData: rows, currentColumns: columns };
    assert.equal(ref.baselineRowCount, 2);
    assert.equal(bestMeasuredScore(rows, columns, objectives, ref).display, '95.00%');
    rows.push([0.6, 0.2, 0], [0.2, 0.9, 1], ['', 0, 0]);
    const server = requestScoreReference(objectives, win);
    assert.equal(server.baselineRowCount, 2);
    assert.deepEqual(server.objectives.map(o => [o.worst, o.best]), [[0.2, 0.4], [-0.5, -0.3], [-0.4, 0]]);
    const roles = Object.fromEntries(columns.map(name => [name, 'objective']));
    const configs = Object.fromEntries(objectives.map(o => [o.name, o]));
    const [observed, best] = buildGlobalSuccessTrendTraces(columns, rows, roles, configs, ref);
    const auto = bestMeasuredScore(rows, columns, objectives, ref);
    assert.equal(auto.display, '165.00%');
    assert.equal(auto.score * 100, best.y.at(-1));
    assert.deepEqual(observed.x, [1, 2, 4, 5]);
    assert.ok(observed.y.at(-1) < 0);
    const [subset] = buildGlobalSuccessTrendTraces(columns, rows, roles, configs, ref, { rowIndices: [3] });
    assert.equal(subset.y[0], best.y.at(-1));
    objectives[0].importance = 10;
    assert.equal(scoreReference(rows, columns, objectives), ref);
    assert.notEqual(bestMeasuredScore(rows, columns, objectives, ref).display, auto.display);
    clearScoreReference();
    assert.equal(requestScoreReference(objectives, win).baselineRowCount, 4);
    objectives[2].target = '0.7';
    assert.equal(requestScoreReference(objectives, win).objectives[2].target, 0.7);
});

test('Auto waits for a scoreable joint reference without treating blanks as no improvement', () => {
    const columns = ['a', 'b'];
    const objectives = columns.map(name => ({ name, type: 'maximize' }));
    const rows = [[1, ''], ['', 8], [1, 1]];
    const ref = scoreReference(rows, columns, objectives);
    assert.equal(ref.status, 'pending');
    const score = bestMeasuredScore(rows, columns, objectives, ref);
    assert.equal(score.score, null);
    const campaign = { stopCondition: { type: 'improvement', value: 1 },
        completedIterations: 0, noImprovementCount: 0, bestScore: null };
    assert.equal(evaluateMeasuredStop(campaign, score.score), false);
    assert.equal(campaign.noImprovementCount, 0);
    assert.equal(campaign.completedIterations, 1);
    rows.push([2, 2]);
    const ready = scoreReference(rows, columns, objectives);
    assert.equal(ready.status, 'ready');
    assert.equal(bestMeasuredScore(rows, columns, objectives, ready).score, 1);
});
import assert from 'node:assert/strict';
import {
    buildProposalRows, mergeProposalResults, removePendingProposalRows,
    autoProgressEntry, bestMeasuredScore, evaluateMeasuredStop
} from '../../static/js/modules/auto_campaign.js';

test('iteration entries use raw measurements and the unrounded reference percentage for either direction', () => {
    for (const type of ['maximize', 'minimize']) {
        clearScoreReference();
        const objectives = [{ name: 'Yield', type }];
        const columns = ['x', 'Yield'];
        const history = [[1, 0.0001], [2, 0.0003]];
        const ref = scoreReference(history, columns, objectives);
        const score = rows => bestMeasuredScore(rows, columns, objectives, ref);
        const batch = [[3, ''], [4, 0.0002], [5, 0.00025]];
        const line = autoProgressEntry('Iteration 2 (BO)', objectives, score(history), score(batch));
        assert.ok(line.includes(type === 'maximize' ? 'Batch best 0.00025 (75.00%)' : 'Batch best 0.0002 (50.00%)'));
        assert.ok(line.endsWith(type === 'maximize' ? 'Best so far 0.0003 (100.00%)' : 'Best so far 0.0001 (100.00%)'));
        const zero = autoProgressEntry('Iteration 3 (BO)', objectives, score(history), score([[6, 0]]));
        assert.ok(zero.includes(type === 'maximize' ? '(-50.00%)' : '(150.00%)'));
    }
});

test('the log distinguishes missing results from a real zero and a pending reference', () => {
    const goals = [{ name: 'cost', type: 'minimize' }];
    const ref = scoreReference([[0]], ['cost'], goals);
    const score = rows => bestMeasuredScore(rows, ['cost'], goals, ref);
    assert.equal(autoProgressEntry('Iteration 1 (TransBO)', goals, score([[0]]), score([['']])),
        'Iteration 1 (TransBO) | cost (minimize, reference %) | Batch best unavailable | Best so far 0.000 (reference pending)');
});

test('the log records target match and weighted global success, including a batch below the incumbent', () => {
    const columns = ['pH', 'yield'];
    const rows = [[-2, 0], [0, 10]];
    const goals = [{ name: 'pH', type: 'target', target: 0, importance: 30 }];
    const line = () => {
        const ref = scoreReference(rows, columns, goals);
        const score = data => bestMeasuredScore(data, columns, goals, ref);
        return autoProgressEntry('Iteration 2 (BO)', goals, score(rows), score([[1, 4], ['', 100]]));
    };
    assert.equal(line(), 'Iteration 2 (BO) | pH match to target 0 | Batch best 50.00% | Best so far 100.00%');
    goals.push({ name: 'yield', type: 'maximize', importance: 70 });
    assert.equal(line(), 'Iteration 2 (BO) | Global Success | Batch best 43.00% | Best so far 100.00%');
});

test('positional measurements update only proposal-owned rows, allow blanks, retain Prior Targets, and reject row count mismatch', () => {
    const columns = ['temperature', 'source', 'yield'];
    const historicalBlank = [20, 'old', ''];
    const dataset = [historicalBlank, [21, 'old', 4]];
    const rows = buildProposalRows(columns, ['temperature'], [{ temperature: 22 }], { source: 'new' });
    const pending = {
        campaign_id: 'campaign-1', proposal_id: 'proposal-1', rows
    };
    dataset.push(rows[0].datasetRow);
    assert.deepEqual(rows[0].datasetRow, [22, 'new', '']);
    assert.throws(() => mergeProposalResults(
        [{ yield: 7 }, { yield: 8 }],
        pending, dataset, columns, ['yield'], { source: 'new' }
    ), err => err.code === 'RESULT_ROW_MISMATCH' && /Received 2.*expected 1/.test(err.message));
    assert.equal(rows[0].datasetRow[2], '');
    mergeProposalResults([{ yield: '' }], pending, dataset, columns, ['yield'], { source: 'new' });
    assert.equal(rows[0].datasetRow[2], '');
    assert.equal(rows[0].datasetRow[1], 'new');
    mergeProposalResults([{ yield: '7' }], pending, dataset, columns, ['yield'], { source: 'new' });
    assert.equal(rows[0].datasetRow[2], 7);
    assert.equal(rows[0].datasetRow[1], 'new');
    assert.equal(historicalBlank[2], '');
});

test('stopping a pending proposal removes its rows without touching historical blanks', () => {
    const oldBlank = [20, ''];
    const dataset = [oldBlank];
    const rows = buildProposalRows(['temperature', 'yield'], ['temperature'], [{ temperature: 22 }]);
    dataset.push(rows[0].datasetRow);
    const kept = removePendingProposalRows(dataset, { rows });
    assert.deepEqual(kept, [oldBlank]);
    assert.equal(kept[0], oldBlank);
});

test('batch identity, supplied features, Prior settings and objective columns are checked before merging', () => {
    const columns = ['x', 'source', 'y'];
    const rows = buildProposalRows(columns, ['x'], [{ x: 2 }, { x: 5 }], { source: 'A' });
    const data = rows.map(row => row.datasetRow);
    const pending = { campaign_id: 'a', proposal_id: 'b', rows };
    assert.deepEqual(rows[0].proposalRow, { x: 2, source: 'A', y: '' });
    const merge = (second, batch = 'b') => mergeProposalResults({
        campaign_id: 'a', proposal_id: batch, rows: [{ y: '1' }, second]
    }, pending, data, columns, ['y'], { source: 'A' });
    assert.throws(() => merge({ y: 3 }, 'old'), /different batch/);
    assert.throws(() => merge({ y: 3, source: 'B' }), /source/);
    assert.throws(() => merge({ y: 3, x: 2 }), /differs/);
    assert.throws(() => merge({ wrong: 3 }), /Missing objective/);
    assert.throws(() => merge({ y: 'NaN' }), /Invalid measurement/);
    assert.deepEqual(data, [[2, 'A', ''], [5, 'A', '']]);
    merge({ y: '0', x: '5.0' });
    assert.deepEqual(data, [[2, 'A', 1], [5, 'A', 0]]);
});

test('an unscorable batch advances iterations without penalizing improvement', () => {
    const campaign = { stopCondition: { type: 'improvement', value: 2 },
        bestScore: 1, completedIterations: 0, noImprovementCount: 1 };
    assert.equal(evaluateMeasuredStop(campaign, 1, Date.now(), false), false);
    assert.equal(campaign.completedIterations, 1);
    assert.equal(campaign.noImprovementCount, 1);
    assert.equal(evaluateMeasuredStop(campaign, 1), true);
});

test('stop scoring uses measured outcomes and a fixed reference', () => {
    const columns = ['yield'];
    const objectives = [{ name: 'yield', type: 'minimize', importance: 100 }];
    const historical = [[10], [8]];
    const reference = scoreReference(historical, columns, objectives);
    const baseline = bestMeasuredScore(historical, columns, objectives, reference);
    assert.equal(baseline.display, '8.000');
    const campaign = {
        completedIterations: 0, bestScore: baseline.score,
        noImprovementCount: 0, optimizerStartTime: 1000,
        stopCondition: { type: 'improvement', value: 2 }
    };
    historical.push([7]);
    assert.equal(evaluateMeasuredStop(campaign,
        bestMeasuredScore(historical, columns, objectives, reference).score, 2000), false);
    assert.equal(campaign.noImprovementCount, 0);
    historical.push([9]);
    assert.equal(evaluateMeasuredStop(campaign,
        bestMeasuredScore(historical, columns, objectives, reference).score, 3000), false);
    assert.equal(campaign.noImprovementCount, 1);
    historical.push([10]);
    assert.equal(evaluateMeasuredStop(campaign,
        bestMeasuredScore(historical, columns, objectives, reference).score, 4000), true);
    assert.equal(campaign.completedIterations, 3);
    assert.deepEqual(reference.objectives.map(o => [o.worst, o.best]), [[-10, -8]]);
});

test('target match uses the campaign-start scale rather than moving min/max', () => {
    const columns = ['a', 'b'];
    const objectives = [
        { name: 'a', type: 'target', target: 10, importance: 50 },
        { name: 'b', type: 'target', target: 20, importance: 50 }
    ];
    const rows = [[0, 0], [8, 18]];
    const reference = scoreReference(rows, columns, objectives);
    const before = bestMeasuredScore(rows, columns, objectives, reference);
    rows.push([10, 20]);
    const after = bestMeasuredScore(rows, columns, objectives, reference);
    assert.equal(after.score, 1);
    assert.equal(after.display, '100.00%');
    assert.deepEqual(reference.objectives.map(o => [o.worst, o.best]), [[-10, 0], [-20, 0]]);
    assert.ok(after.score > before.score);
});
