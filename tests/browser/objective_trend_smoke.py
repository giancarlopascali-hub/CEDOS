"""Check objective-aware best-so-far lines in BO and TransBO.

Run against a local CEDOS server, for example:
    .venv/Scripts/python tests/browser/objective_trend_smoke.py http://127.0.0.1:5095

Representative measured results exercise the actual objective controls and
Plotly renderer without starting optimizer jobs or an Auto hardware campaign.
"""

from pathlib import Path
import sys

from playwright.sync_api import sync_playwright


BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5002").rstrip("/")
ROOT = Path(__file__).resolve().parents[2]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT = ROOT / ".local" / "objective-trend-smoke"


def traces(page, plot_id):
    return page.evaluate("""id => document.getElementById(id).data.map(trace => ({
        x: trace.x, y: trace.y, name: trace.name, meta: trace.meta,
        line: trace.line, customdata: trace.customdata
    }))""", plot_id)


def wait_best(page, plot_id, objective, expected):
    page.wait_for_function("""({id, objective, expected}) => {
        const trace = document.getElementById(id).data?.find(t =>
            t.meta?.objective === objective && t.meta?.kind === 'best-so-far');
        return trace && JSON.stringify(trace.y) === JSON.stringify(expected);
    }""", arg={"id": plot_id, "objective": objective, "expected": expected})


def check_optimizer(page, module):
    print(f"Checking {module} initial mixed-goal chart", flush=True)
    plot_id = "trend-plot" if module == "bo" else "tbo-trend-plot"
    section = "bo-visualization-section" if module == "bo" else "tbo-visualization-section"
    prefix = "bo-o" if module == "bo" else "tbo-obj"
    include_class = "bo-o-include" if module == "bo" else "tbo-obj-inc"

    # Apply representative mixed-goal results, including missing and failed rows.
    page.evaluate("""module => {
        window.currentColumns = ['x', 'Max', 'Min', 'Target'];
        window.columnRoles = {x: 'feature', Max: 'objective', Min: 'objective', Target: 'objective'};
        window.currentData = [
            [1, 3, 8, -5], [2, 1, 6, 4], [3, null, 'failed', ''],
            [4, 7, 9, -2], [5, 6, 4, 2], [6, 'NaN', 'Infinity', 'oops'],
            [7, 5, 5, 0.5]
        ];
        window.boFeatureConfigs = {x: {type: 'continuous', range: '[1, 8]', included: true}};
        window.saFeatureConfigs = {x: {type: 'continuous', range: '[1, 8]', included: true}};
        window.objectiveConfigs = {
            Max: {name: 'Max', type: 'maximize', target: '', importance: 33.3333, included: true},
            Min: {name: 'Min', type: 'minimize', target: '', importance: 33.3333, included: true},
            Target: {name: 'Target', type: 'target', target: '0', importance: 33.3333, included: true}
        };
        window.cedos.notifyDatasetMutation('Dataset uploaded');
        window.switchModule(module);
    }""", module)
    page.locator(f"#{section}").wait_for(state="visible")
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5])
    chart = traces(page, plot_id)
    assert len(chart) == 6, chart
    for objective, expected in {
        "Max": [3, 3, 7, 7, 7], "Min": [8, 6, 6, 4, 4],
        "Target": [-5, 4, -2, -2, 0.5]
    }.items():
        observed = next(trace for trace in chart
                        if trace["meta"]["objective"] == objective
                        and trace["meta"]["kind"] == "observed")
        best = next(trace for trace in chart
                    if trace["meta"]["objective"] == objective
                    and trace["meta"]["kind"] == "best-so-far")
        assert best["y"] == expected, best
        assert best["x"] == observed["x"] == [1, 2, 4, 5, 7]
        assert best["line"]["dash"] == "dash"
        assert best["line"]["color"] == observed["line"]["color"]

    # Editing the real Objectives tab must update the visible plot immediately.
    print(f"Checking {module} objective controls", flush=True)
    page.locator(f'.tab-btn[data-tab="{module}-objectives-tab"]').click()
    page.locator(f'.{prefix}-type[data-col="Max"]').select_option("minimize")
    wait_best(page, plot_id, "Max", [3, 1, 1, 1, 1])
    assert page.locator(f"#{section}").is_visible()
    page.locator(f'.{prefix}-type[data-col="Max"]').select_option("maximize")
    wait_best(page, plot_id, "Max", [3, 3, 7, 7, 7])

    target_input = page.locator(f'.{prefix}-target[data-col="Target"]')
    target_input.fill("3")
    target_input.press("Tab")
    wait_best(page, plot_id, "Target", [-5, 4, 4, 4, 4])
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("0")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5])

    # An unfinished target must not silently behave as target zero.
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    page.wait_for_function("""id => {
        const data = document.getElementById(id).data;
        return data?.some(t => t.meta?.objective === 'Target' && t.meta?.kind === 'observed')
            && !data.some(t => t.meta?.objective === 'Target' && t.meta?.kind === 'best-so-far');
    }""", arg=plot_id)
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("0")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5])

    page.locator(f'.{include_class}[data-col="Min"]').uncheck()
    page.wait_for_function("""id => document.getElementById(id).data?.length === 4""", arg=plot_id)
    assert not any(trace["meta"]["objective"] == "Min" for trace in traces(page, plot_id))
    page.locator(f'.{include_class}[data-col="Min"]').check()
    wait_best(page, plot_id, "Min", [8, 6, 6, 4, 4])

    # A pending Auto row contributes no objective; measured values appear when
    # returning from Auto to its active optimizer, using the updated dataset.
    print(f"Checking {module} Auto result refresh and PNG", flush=True)
    page.locator("#cedos-auto-toggle").check()
    page.locator('.module-btn[data-module="auto"]').click()
    page.evaluate("""() => {
        window.currentData.push([8, '', '', '']);
        window.cedos.notifyDatasetMutation('Auto staged a proposal');
    }""")
    page.locator(f'.module-btn[data-module="{module}"]').click()
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5])
    page.locator('.module-btn[data-module="auto"]').click()
    page.evaluate("""() => {
        window.currentData[7] = [8, 10, 2, 0];
        window.cedos.notifyDatasetMutation('Auto merged measured results');
    }""")
    page.locator(f'.module-btn[data-module="{module}"]').click()
    wait_best(page, plot_id, "Max", [3, 3, 7, 7, 7, 10])
    wait_best(page, plot_id, "Min", [8, 6, 6, 4, 4, 2])
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5, 0])

    # A hardware result can also arrive while its optimizer trend is visible.
    # The dataset event must repaint it without a module switch.
    page.evaluate("""() => {
        window.currentData.push([9, 11, 1, 0]);
        window.cedos.notifyDatasetMutation('Auto merged measured results');
    }""")
    wait_best(page, plot_id, "Max", [3, 3, 7, 7, 7, 10, 11])
    wait_best(page, plot_id, "Min", [8, 6, 6, 4, 4, 2, 1])
    wait_best(page, plot_id, "Target", [-5, 4, -2, -2, 0.5, 0, 0])
    assert page.locator(f"#{section}").is_visible()
    page.locator(f"#{plot_id}").screenshot(path=str(OUTPUT / f"{module}-trend.png"))
    exported = page.evaluate("""id => Plotly.toImage(document.getElementById(id), {
        format: 'png', width: 1200, height: 500
    })""", plot_id)
    assert exported.startswith("data:image/png;base64,") and len(exported) > 10000


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fixture = ROOT / ".local" / "sa-report-smoke" / "plotly-2.24.1.min.js"
    if fixture.exists():
        plotly_js = fixture.read_text(encoding="utf-8")
    else:
        from plotly.offline.offline import get_plotlyjs
        plotly_js = get_plotlyjs()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=CHROME)
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.route("https://cdn.plot.ly/plotly-2.24.1.min.js", lambda route: route.fulfill(
                status=200, content_type="text/javascript", body=plotly_js))
            page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
            response = page.goto(BASE, wait_until="domcontentloaded", timeout=45000)
            assert response.status == 200
            page.wait_for_function("Boolean(window.cedos) && Boolean(window.Plotly)")
            # Objective edits also redraw the separate 3D Pareto chart. Isolate
            # its software WebGL cost; trend rendering and PNG export stay real.
            page.evaluate("""() => {
                const newPlot = Plotly.newPlot.bind(Plotly);
                Plotly.newPlot = (target, ...args) => {
                    const id = typeof target === 'string' ? target : target?.id;
                    return id === 'pareto-plot' ? Promise.resolve() : newPlot(target, ...args);
                };
            }""")
            print("Loaded app and Plotly", flush=True)
            check_optimizer(page, "bo")
            page.locator("#cedos-transbo-toggle").check()
            check_optimizer(page, "tbo")
            assert not errors, errors
            print("BO/TransBO best-so-far goals, objective edits, Auto result refresh, and PNG export verified.")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
