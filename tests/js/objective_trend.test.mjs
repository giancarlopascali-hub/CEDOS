import test from 'node:test';
import assert from 'node:assert/strict';
import {
    buildObjectiveTrendTraces, getTrendObjectives, globalSuccessReferenceKey,
    createGlobalSuccessReference, buildGlobalSuccessTrendTraces
} from '../../static/js/modules/objective_trend.js';

function traces(values, config = {}) {
    return buildObjectiveTrendTraces(['result'], values.map(value => [value]),
        { result: 'objective' }, { result: config });
}

test('best-so-far follows maximize and minimize in measured units and row order', () => {
    const values = [4, 2, 9, 3, 9, 1];
    assert.deepEqual(traces(values, { type: 'maximize' })[1].y, [4, 4, 9, 9, 9, 9]);
    assert.deepEqual(traces(values, { type: 'minimize' })[1].y, [4, 2, 2, 2, 2, 1]);
    const [observed, best] = traces(values);
    assert.deepEqual(observed.y, values);
    assert.deepEqual(best.x, [1, 2, 3, 4, 5, 6]);
    assert.equal(best.line.shape, 'hv');
    assert.equal(best.line.dash, 'solid');
    assert.equal(observed.mode, 'markers');
    assert.equal(best.line.color, observed.marker.color);
});

test('target keeps the closest observed value, earliest ties, and a valid zero target', () => {
    const [, best] = traces([-5, 4, -2, 2, 0.5, 0, -0.1], { type: 'target', target: '0' });
    assert.deepEqual(best.y, [-5, 4, -2, -2, 0.5, 0, 0]);
    assert.deepEqual(best.customdata, [[1, 5], [2, 4], [3, 2], [3, 2], [5, 0.5], [6, 0], [6, 0]]);
    assert.deepEqual(traces([2, 8, 4, 6, 5], { type: 'target', target: 5 })[1].y, [2, 2, 4, 4, 5]);
});

test('pending, failed, malformed, and infinite values cannot become incumbents', () => {
    const [observed, best] = traces([null, '', ' ', false, true, undefined, NaN, Infinity,
        '-Infinity', 'failed', '12oops', 0, ' -2.5 ', '1e2']);
    assert.deepEqual(observed.x, [12, 13, 14]);
    assert.deepEqual(observed.y, [0, -2.5, 100]);
    assert.deepEqual(best.x, [12, 13, 14]);
    assert.deepEqual(best.y, [0, 0, 100]);
    assert.deepEqual(traces(['', 'failed', Infinity]), []);
});

test('an unspecified target never silently uses zero', () => {
    for (const target of ['', ' ', undefined, null, 'invalid', Infinity]) {
        const result = traces([1, 2], { type: 'target', target });
        assert.equal(result.length, 1);
        assert.equal(result[0].meta.kind, 'observed');
    }
});

test('objectives keep independent goals and units, with features, priors and excluded objectives omitted', () => {
    const result = buildObjectiveTrendTraces(['feature', 'max', 'prior', 'min', 'excluded'],
        [[1, 10, 99, 1000, 8], [2, 20, 100, 900, 9]],
        { feature: 'feature', max: 'objective', prior: 'prior', min: 'objective', excluded: 'objective' },
        { max: { type: 'maximize', importance: 1 }, min: { type: 'minimize', importance: 99 },
            excluded: { included: false } });
    assert.deepEqual(result.map(trace => trace.meta.objective), ['max', 'max', 'min', 'min']);
    assert.deepEqual(result[1].y, [10, 20]);
    assert.deepEqual(result[3].y, [1000, 900]);
    assert.notEqual(result[1].line.color, result[3].line.color);
});

test('new measured rows extend the best line while pending rows do not', () => {
    const data = [[3], [1]];
    const build = () => buildObjectiveTrendTraces(['result'], data, { result: 'objective' });
    data.push(['']);
    assert.deepEqual(build()[1].y, [3, 3]);
    data[2][0] = 5;
    assert.deepEqual(build()[1].y, [3, 3, 5]);
    assert.deepEqual(build()[1].x, [1, 2, 3]);
});

test('raw objective views filter rows without renumbering and retain objective colours', () => {
    const columns = ['a', 'b'];
    const data = [[1, 4], [5, 2], [2, 8], [9, 1]];
    const roles = { a: 'objective', b: 'objective' };
    const all = buildObjectiveTrendTraces(columns, data, roles);
    const selected = buildObjectiveTrendTraces(columns, data, roles, {}, {
        rowIndices: [3, 1], objectiveNames: ['b']
    });
    assert.deepEqual(selected[0].x, [2, 4]);
    assert.deepEqual(selected[0].y, [2, 1]);
    assert.deepEqual(selected[1].y, [2, 2]);
    assert.equal(selected[0].marker.color, all[2].marker.color);
    assert.deepEqual(buildObjectiveTrendTraces(columns, data, roles, {}, { rowIndices: [] }), []);
    assert.deepEqual(buildObjectiveTrendTraces(columns, data, roles, {}, { objectiveNames: [] }), []);
    assert.equal(traces(Array.from({ length: 1001 }, (_, index) => index))[0].mode, 'markers');
});

function globalFixture(columns, data, configs = {}) {
    const roles = Object.fromEntries(columns.map(column => [column, 'objective']));
    const reference = createGlobalSuccessReference(columns, data, roles, configs);
    const build = (rows = data, liveConfigs = configs, options = {}) =>
        buildGlobalSuccessTrendTraces(columns, rows, roles, liveConfigs, reference, options);
    return { roles, reference, build };
}

function closeValues(actual, expected) {
    assert.equal(actual.length, expected.length);
    actual.forEach((value, index) => assert.ok(Math.abs(value - expected[index]) < 1e-9,
        `${value} differs from expected ${expected[index]}`));
}

test('global reference and score respect mixed directions, targets and objective importance', () => {
    const columns = ['yield', 'cost', 'target'];
    const data = [[0, 100, 10], [10, 0, 0]];
    const configs = {
        yield: { type: 'maximize', importance: 20 },
        cost: { type: 'minimize', importance: 30 },
        target: { type: 'target', target: 0, importance: 50 }
    };
    const { reference, build } = globalFixture(columns, data, configs);
    assert.equal(reference.status, 'ready');
    assert.equal(reference.baselineRowCount, 2);
    assert.deepEqual(reference.objectives.map(({ worst, best, span }) => [worst, best, span]),
        [[0, 10, 10], [-100, -0, 100], [-10, 0, 10]]);
    const [observed, best] = build([...data, [20, -50, -5], [5, 50, -5]]);
    closeValues(observed.y, [0, 100, 110, 50]);
    closeValues(best.y, [0, 100, 110, 110]);
    assert.equal(observed.mode, 'markers');
    assert.equal(best.line.shape, 'hv');
    assert.equal(best.line.dash, 'solid');
    assert.equal(observed.meta.objective, '__global_success__');
    assert.equal(best.meta.kind, 'best-so-far');
});

test('frozen global reference preserves historical scores and does not cap later improvement', () => {
    const data = [[0, 0], [10, 10]];
    const { reference, build } = globalFixture(['a', 'b'], data);
    const snapshot = structuredClone(reference);
    closeValues(build()[0].y, [0, 100]);
    data.push([20, 20], [-10, -10]);
    closeValues(build()[0].y, [0, 100, 200, -100]);
    closeValues(build()[1].y, [0, 100, 200, 200]);
    data[0] = [5, 5];
    closeValues(build()[0].y, [50, 100, 200, -100]);
    assert.deepEqual(reference, snapshot);
});

test('global success scores complete real experiments rather than combining independent maxima', () => {
    const data = [[0, 10], [10, 0], [100, ''], [null, 100], ['failed', 100],
        [Infinity, 100], [' ', 100], [true, 100], ['12oops', 100]];
    const { reference, build } = globalFixture(['a', 'b'], data);
    assert.equal(reference.baselineRowCount, 2);
    assert.deepEqual(build()[0].x, [1, 2]);
    closeValues(build()[0].y, [50, 50]);
    closeValues(build()[1].y, [50, 50]);
    assert.deepEqual(build()[1].customdata, [[1], [1]]);
});

test('global weighting can change deliberately without changing reference bounds', () => {
    const columns = ['a', 'b'];
    const data = [[0, 10], [10, 0]];
    const configs = { a: { importance: 90 }, b: { importance: 10 } };
    const { roles, reference, build } = globalFixture(columns, data, configs);
    closeValues(build()[0].y, [10, 90]);
    const zeroWeights = { a: { importance: 0 }, b: { importance: -10 } };
    closeValues(build(data, zeroWeights)[0].y, [50, 50]);
    assert.equal(reference.signature, globalSuccessReferenceKey(columns, roles, zeroWeights));
    const reverseWeights = { a: { importance: 10 }, b: { importance: 90 } };
    closeValues(build(data, reverseWeights)[0].y, [90, 10]);
    const largeWeights = { a: { importance: 1e308 }, b: { importance: 1e308 } };
    closeValues(build(data, largeWeights)[0].y, [50, 50]);
});

test('global scope uses full-data reference and original row order', () => {
    const { build } = globalFixture(['a', 'b'], [[0, 0], [5, 5], [3, 3], [10, 10]]);
    const [observed, best] = build(undefined, undefined, { rowIndices: [2, 1] });
    assert.deepEqual(observed.x, [2, 3]);
    closeValues(observed.y, [50, 30]);
    closeValues(best.y, [50, 50]);
    assert.deepEqual(best.customdata, [[2], [2]]);
    assert.deepEqual(build(undefined, undefined, { rowIndices: [] }), []);
});

test('target references use the ideal target, including zero, with stable best-score ties', () => {
    const configs = { target: { type: 'target', target: '0' } };
    const { reference, build } = globalFixture(['target'], [[-10], [4]], configs);
    assert.equal(reference.objectives[0].best, 0);
    const [observed, best] = build([[-10], [4], [-2], [2], [0]]);
    closeValues(observed.y, [0, 60, 80, 80, 100]);
    closeValues(best.y, [0, 60, 80, 80, 100]);
    assert.deepEqual(best.customdata, [[1], [2], [3], [3], [5]]);
});

test('missing reference ranges and invalid targets provide a pending reason', () => {
    for (const [data, config] of [
        [[], {}], [[['failed']], {}], [[[1], [1]], {}],
        [[[0], [0]], { type: 'target', target: 0 }],
        [[[1], [2]], { type: 'target', target: '' }],
        [[[1], [2]], { type: 'unknown' }]
    ]) {
        const { reference, build } = globalFixture(['a'], data, { a: config });
        assert.equal(reference.status, 'pending');
        assert.ok(reference.reason.length > 0);
        assert.deepEqual(build(), []);
    }
    const { reference } = globalFixture(['a', 'b'], [[1, 2], [1, 3]]);
    assert.match(reference.reason, /a/);
    assert.equal(reference.baselineRowCount, 2);
});

test('reference goals and included objective changes invalidate a stale reference', () => {
    const columns = ['a', 'b'];
    const data = [[0, 0], [1, 1]];
    const { roles, reference, build } = globalFixture(columns, data);
    for (const configs of [{ a: { type: 'minimize' } }, { b: { included: false } },
        { a: { type: 'target', target: 0 } }]) {
        assert.notEqual(reference.signature, globalSuccessReferenceKey(columns, roles, configs));
        assert.deepEqual(build(data, configs), []);
    }
    assert.deepEqual(buildGlobalSuccessTrendTraces(columns, data, roles, {}, null), []);
    assert.deepEqual(getTrendObjectives(['f', 'a', 'b'], { f: 'feature', a: 'objective', b: 'objective' }, {
        a: { type: 'target', target: '0', importance: -1 }, b: { included: false }
    }), [{ name: 'a', type: 'target', target: 0, importance: 0 }]);
});
