import test from 'node:test';
import assert from 'node:assert/strict';
import {
    buildProposalRows, mergeProposalResults, removePendingProposalRows,
    scoreReference, bestMeasuredScore, evaluateMeasuredStop
} from '../../static/js/modules/auto_campaign.js';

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
    assert.deepEqual(reference.yield, { min: 8, max: 10, scale: 2 });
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
    assert.equal(after.display, '100.0%');
    assert.deepEqual(reference, {
        a: { min: 0, max: 8, scale: 10 },
        b: { min: 0, max: 18, scale: 20 }
    });
    assert.ok(after.score > before.score);
});
