import test from 'node:test';
import assert from 'node:assert/strict';
import { buildObjectiveTrendTraces } from '../../static/js/modules/objective_trend.js';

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
    assert.equal(best.line.dash, 'dash');
    assert.equal(best.line.color, observed.line.color);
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
