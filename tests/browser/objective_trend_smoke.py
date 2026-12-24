"""Exercise trend views, fixed Global Success references and TransBO scope.

Run against a local CEDOS server:
    .venv/Scripts/python tests/browser/objective_trend_smoke.py http://127.0.0.1:5095

Trend rendering and PNG export use real Plotly. The unrelated 3D Pareto
renderer is isolated to avoid software WebGL cost during objective edits.
"""

import csv
import json
from pathlib import Path
import sys
from playwright.sync_api import sync_playwright

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5002").rstrip("/")
ROOT = Path(__file__).resolve().parents[2]
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
OUTPUT = ROOT / ".local" / "objective-trend-smoke"
GLOBAL = "__global_success__"
RAW_X = [1, 2, 4, 5, 7, 8, 9]
MATCH_X = [1, 2, 5, 7]
BASE_ROWS = [[3, 8, -5], [1, 6, 4], [7, 9, -2], [6, 4, 2],
             [5, 5, 0.5], [100, -100, 0], [200, -200, 0]]


def plot_id(module):
    return "trend-plot" if module == "bo" else "tbo-trend-plot"


def series(page, module, objective, kind="observed"):
    return page.evaluate("""({id, objective, kind}) => {
        const t = document.getElementById(id).data?.find(t =>
            t.meta?.objective === objective && t.meta?.kind === kind);
        return t ? {x:t.x, y:t.y, mode:t.mode, line:t.line, customdata:t.customdata} : null;
    }""", {"id": plot_id(module), "objective": objective, "kind": kind})


def wait_series(page, module, objective, x, y, kind="observed"):
    page.wait_for_function("""({id, objective, kind, x, y}) => {
        const t = document.getElementById(id).data?.find(t =>
            t.meta?.objective === objective && t.meta?.kind === kind);
        return t && JSON.stringify(t.x) === JSON.stringify(x) && t.y.length === y.length
            && t.y.every((value, i) => Math.abs(value - y[i]) < 1e-7);
    }""", arg={"id": plot_id(module), "objective": objective, "kind": kind, "x": x, "y": y})


def select_view(page, module, value):
    page.locator(f"#{module}-trend-objective-select").select_option(value)


def download_trend(page, module):
    with page.expect_download() as event:
        page.locator(f"#{module}-trend-csv").click()
    file = event.value
    assert file.suggested_filename.endswith(".csv")
    with file.path().open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def global_score(values):
    # Independent fixture bounds: Max [1,200], Min [9,-200], Target worst -5/ideal 0.
    maximum, minimum, target = values
    return 100 * ((maximum - 1) / 199 + (9 - minimum) / 209 + (5 - abs(target)) / 5) / 3


def set_fixture(page):
    page.evaluate("""() => {
        window.cedos.setTransBOEnabled(false);
        window.currentColumns = ['x','Batch','Context','Max','Min','Target'];
        window.columnRoles = {x:'feature', Batch:'feature', Context:'feature',
            Max:'objective', Min:'objective', Target:'objective'};
        window.currentData = [
            [1,10,'current',3,8,-5], [2,12,'current',1,6,4],
            [3,11,'current',null,'failed',''], [4,15,'other',7,9,-2],
            [5,9,'current',6,4,2], [6,8,'current','NaN','Infinity','oops'],
            [7,11,'current',5,5,0.5], [8,10,'other',100,-100,0],
            [9,30,'current',200,-200,0]
        ];
        window.boFeatureConfigs = {
            x:{type:'continuous',range:'[1,12]',included:true},
            Batch:{type:'continuous',range:'[0,30]',included:true},
            Context:{type:'categorical',range:'[current, other]',choices:['current','other'],included:true}
        };
        window.saFeatureConfigs = structuredClone(window.boFeatureConfigs);
        window.priorConfigs = {};
        window.objectiveConfigs = {
            Max:{name:'Max',type:'maximize',target:'',importance:100/3,included:true},
            Min:{name:'Min',type:'minimize',target:'',importance:100/3,included:true},
            Target:{name:'Target',type:'target',target:'0',importance:100/3,included:true}
        };
        window.cedos.notifyDatasetMutation('Dataset uploaded');
        window.switchModule('bo');
    }""")


def check_raw_views(page, module):
    print(f"Checking {module} measurement points and live objective controls", flush=True)
    prefix = "bo-o" if module == "bo" else "tbo-obj"
    include_class = "bo-o-include" if module == "bo" else "tbo-obj-inc"
    if module == "tbo":
        page.locator("#tbo-trend-scope-select").select_option("all")
    select_view(page, module, "all")
    for objective, expected in {
        "Max":[3,3,7,7,7,100,200], "Min":[8,6,6,4,4,-100,-200],
        "Target":[-5,4,-2,-2,0.5,0,0]
    }.items():
        wait_series(page,module,objective,RAW_X,expected,"best-so-far")
        assert series(page,module,objective)["mode"] == "markers"
        best = series(page,module,objective,"best-so-far")
        assert best["line"]["dash"] == "solid" and best["line"]["shape"] == "hv"
    select_view(page,module,"objective:Max")
    page.locator(f'.tab-btn[data-tab="{module}-objectives-tab"]').click()
    goal = page.locator(f'.{prefix}-type[data-col="Max"]')
    if module == "tbo":
        # Native input events checkpoint microtasks between capture and target handlers.
        goal.press("ArrowDown")
        assert goal.input_value() == "minimize"
    else:
        goal.select_option("minimize")
    wait_series(page,module,"Max",RAW_X,[3,1,1,1,1,1,1],"best-so-far")
    page.locator(f'.{prefix}-type[data-col="Max"]').select_option("maximize")
    wait_series(page,module,"Max",RAW_X,[3,3,7,7,7,100,200],"best-so-far")
    select_view(page,module,"objective:Target")
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("3")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    wait_series(page,module,"Target",RAW_X,[-5,4,4,4,4,4,4],"best-so-far")
    exported = download_trend(page, module)
    assert {row["Objective"] for row in exported} == {"Target"}
    assert {row["Target"] for row in exported} == {"3"}
    best_rows = [row for row in exported if row["Series"] == "best-so-far"]
    assert [float(row["Value"]) for row in best_rows] == [-5,4,4,4,4,4,4]
    assert [int(row["Value observed at row"]) for row in best_rows] == [1,2,2,2,2,2,2]
    # Hide the measurements using the same Plotly state that a legend click changes.
    page.evaluate("id => Plotly.restyle(id, {visible:'legendonly'}, [0])", plot_id(module))
    assert {row["Series"] for row in download_trend(page,module)} == {"best-so-far"}
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    page.wait_for_function("""id => {
        const d = document.getElementById(id).data;
        return d?.some(t => t.meta?.kind === 'observed')
            && !d.some(t => t.meta?.kind === 'best-so-far');
    }""",arg=plot_id(module))
    page.locator(f'.{prefix}-target[data-col="Target"]').fill("0")
    page.locator(f'.{prefix}-target[data-col="Target"]').press("Tab")
    wait_series(page,module,"Target",RAW_X,[-5,4,-2,-2,0.5,0,0],"best-so-far")
    select_view(page,module,"all")
    page.locator(f'.{include_class}[data-col="Min"]').uncheck()
    select_view(page,module,"all")
    page.wait_for_function("""id => !document.getElementById(id).data?.some(t =>
        t.meta?.objective === 'Min')""",arg=plot_id(module))
    page.locator(f'.{include_class}[data-col="Min"]').check()
    select_view(page,module,"all")
    wait_series(page,module,"Min",RAW_X,[8,6,6,4,4,-100,-200],"best-so-far")


def screenshot_and_export(page, module, name):
    page.locator(f"#{plot_id(module)}").screenshot(path=str(OUTPUT / f"{name}.png"))
    png = page.evaluate("""id => Plotly.toImage(document.getElementById(id), {
        format:'png',width:1200,height:500
    })""",plot_id(module))
    assert png.startswith("data:image/png;base64,") and len(png) > 10000


def check_global_and_auto(page):
    print("Checking fixed Global Success reference and Auto measurements", flush=True)
    set_fixture(page)
    assert page.locator("#bo-trend-objective-select").input_value() == "global"
    expected = [global_score(row) for row in BASE_ROWS]
    wait_series(page,"bo",GLOBAL,RAW_X,expected)
    assert series(page,"bo",GLOBAL)["mode"] == "markers"
    page.locator("#bo-trend-reference-reset").click()
    wait_series(page,"bo",GLOBAL,RAW_X,expected)
    reference_text = page.locator("#bo-trend-reference-details").text_content()
    assert reference_text.strip()
    page.evaluate("""() => {
        window.currentData.push([10,10,'current','','','']);
        window.cedos.notifyDatasetMutation('Auto staged a proposal');
    }""")
    wait_series(page,"bo",GLOBAL,RAW_X,expected)
    page.evaluate("""() => {
        window.currentData[9] = [10,10,'current',1000,-1000,0];
        window.cedos.notifyDatasetMutation('Auto merged measured results');
    }""")
    extended = expected + [global_score([1000,-1000,0])]
    wait_series(page,"bo",GLOBAL,RAW_X+[10],extended)
    assert extended[-1] > 100
    auto = page.evaluate("window.getBestScoreAndLabel()")
    assert abs(auto["score"] * 100 - extended[-1]) < 1e-7
    assert auto["display"] == f"{extended[-1]:.2f}%"
    exported = download_trend(page, "bo")
    observed = [row for row in exported if row["Series"] == "observed"]
    assert abs(float(observed[-1]["Value"]) - extended[-1]) < 1e-7
    settings = [row for row in exported if row["Record type"] == "Setting"]
    assert next(row["Setting value"] for row in settings if row["Setting"] == "Reference experiments") == str(len(BASE_ROWS))
    bounds = [row for row in settings if row["Setting"].startswith("Reference at 100%")]
    assert [float(row["Setting value"]) for row in bounds] == [200, -200, 0]
    assert page.locator("#bo-trend-reference-details").text_content() == reference_text
    page.evaluate("""() => {
        window.currentData.push([11,10,'other',2000,'',0]);
        window.cedos.notifyDatasetMutation('Auto merged measured results');
    }""")
    wait_series(page,"bo",GLOBAL,RAW_X+[10],extended)
    page.evaluate("window.cedos.setCampaignState('awaiting_hardware')")
    assert page.locator("#bo-trend-objective-select").is_enabled()
    select_view(page,"bo","objective:Max")
    wait_series(page,"bo","Max",RAW_X+[10,11],[3,1,7,6,5,100,200,1000,2000])
    select_view(page,"bo","global")
    wait_series(page,"bo",GLOBAL,RAW_X+[10],extended)
    page.evaluate("window.cedos.setCampaignState('idle')")
    screenshot_and_export(page,"bo","bo-global-stable")
    page.locator("#bo-trend-reference-reset").click()
    page.wait_for_function("""id => {
        const t = document.getElementById(id).data?.find(t => t.meta?.kind === 'observed');
        return t && Math.abs(t.y[t.y.length-1] - 100) < 1e-7;
    }""",arg=plot_id("bo"))
    assert page.locator("#bo-trend-reference-details").text_content() != reference_text
    assert page.evaluate("window.getBestScoreAndLabel().display") == "100.00%"


def check_transbo_scope(page):
    print("Checking TransBO Prior matching, shared scale and scope failures", flush=True)
    set_fixture(page)
    expected = [global_score(row) for row in BASE_ROWS]
    wait_series(page,"bo",GLOBAL,RAW_X,expected)
    baseline_text = page.locator("#bo-trend-reference-details").text_content()
    page.evaluate("""() => {
        window.cedos.setTransBOEnabled(true);
        window.columnRoles.Batch = 'prior'; window.columnRoles.Context = 'prior';
        window.priorConfigs = {
            Batch:{col_type:'numerical',target_value:10,tolerance:2,prior_weight:50},
            Context:{col_type:'categorical',target_value:'current',prior_weight:50}
        };
        window.priorCombineRule = 'multiply';
        window.cedos.notifyConfigMutation('Dataset column role changed');
        window.switchModule('tbo');
    }""")
    assert page.locator("#tbo-trend-scope-select").input_value() == "matches"
    assert page.locator("#tbo-trend-objective-select").input_value() == "global"
    subset = [expected[i] for i in (0,1,3,4)]
    wait_series(page,"tbo",GLOBAL,MATCH_X,subset)
    assert page.locator("#tbo-trend-reference-details").text_content() == baseline_text
    matched = download_trend(page, "tbo")
    assert {row["Dataset scope"] for row in matched} == {"Current Prior matches"}
    assert {int(row["Experiment (dataset row)"]) for row in matched if row["Record type"] == "Point"} == set(MATCH_X)
    priors = [json.loads(row["Setting value"]) for row in matched if row["Setting"].startswith("Prior: ")]
    assert {p["name"] for p in priors} == {"Batch","Context"}
    select_view(page,"tbo","objective:Max")
    wait_series(page,"tbo","Max",MATCH_X,[3,3,6,6],"best-so-far")
    page.locator("#tbo-trend-scope-select").select_option("all")
    wait_series(page,"tbo","Max",RAW_X,[3,3,7,7,7,100,200],"best-so-far")
    select_view(page,"tbo","global")
    wait_series(page,"tbo",GLOBAL,RAW_X,expected)
    all_data = download_trend(page, "tbo")
    assert {row["Dataset scope"] for row in all_data} == {"All data"}
    assert {int(row["Experiment (dataset row)"]) for row in all_data if row["Record type"] == "Point"} == set(RAW_X)
    page.locator("#tbo-trend-scope-select").select_option("matches")
    wait_series(page,"tbo",GLOBAL,MATCH_X,subset)
    screenshot_and_export(page,"tbo","tbo-global-current-priors")
    page.evaluate("""() => {
        window.priorConfigs.Context.target_value = 'absent';
        window.cedos.notifyConfigMutation('Manual setup changed');
    }""")
    page.wait_for_function("""() => {
        const p = document.getElementById('tbo-trend-plot');
        return (!p.data || !p.data.length) && /no .*?(rows|matches|measurements)/i.test(
            p.textContent + document.getElementById('tbo-trend-info').textContent);
    }""")
    page.evaluate("""() => {
        window.priorConfigs.Context.target_value = 'current';
        window.cedos.notifyConfigMutation('Manual setup changed');
    }""")
    wait_series(page,"tbo",GLOBAL,MATCH_X,subset)
    page.route("**/transfer_trend_scope",lambda route: route.fulfill(status=500,
        content_type="application/json",body='{"error":"Scope test unavailable"}'))
    page.evaluate("window.cedos.notifyConfigMutation('Manual setup changed')")
    page.get_by_text("Scope test unavailable",exact=False).wait_for()
    assert not series(page,"tbo",GLOBAL), "Scope failure must not fall back to all data"
    assert page.locator("#tbo-trend-csv").is_disabled()
    page.unroute("**/transfer_trend_scope")
    check_stale_scope_response(page,expected)
    page.evaluate("window.cedos.setCampaignState('awaiting_hardware')")
    assert page.locator("#tbo-trend-scope-select").is_enabled()
    page.locator("#tbo-trend-scope-select").select_option("all")
    wait_series(page,"tbo",GLOBAL,RAW_X,expected)
    page.evaluate("window.cedos.setCampaignState('idle')")


def check_stale_scope_response(page, expected):
    page.locator("#tbo-trend-scope-select").select_option("all")
    wait_series(page,"tbo",GLOBAL,RAW_X,expected)
    page.evaluate("""() => {
        const originalFetch = window.fetch; window.__scopeOriginalFetch = originalFetch;
        let hold = true;
        window.fetch = (input,init) => {
            if (hold && String(input).includes('/transfer_trend_scope')) {
                hold = false;
                return new Promise(resolve => window.__releaseScope = () => resolve(new Response(
                    JSON.stringify({row_indices:[0],total_rows:9,valid_rows:7,
                        eligible_rows:1,matched_rows:1,prior_count:2}),
                    {status:200,headers:{'Content-Type':'application/json'}})));
            }
            return originalFetch(input,init);
        };
    }""")
    page.locator("#tbo-trend-scope-select").select_option("matches")
    page.wait_for_function("typeof window.__releaseScope === 'function'")
    assert page.locator("#tbo-trend-csv").is_disabled()
    page.locator("#tbo-trend-scope-select").select_option("all")
    wait_series(page,"tbo",GLOBAL,RAW_X,expected)
    page.evaluate("""async () => {
        window.__releaseScope();
        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        window.fetch = window.__scopeOriginalFetch;
    }""")
    wait_series(page,"tbo",GLOBAL,RAW_X,expected)


def check_late_prior_detection(page):
    print("Checking Prior type detection and a newer manual edit on the same TransBO tab", flush=True)
    set_fixture(page)
    page.locator("#cedos-transbo-toggle").check()
    page.locator("#tbo-trend-scope-select").select_option("matches")
    # Let the categorical preview finish before releasing automatic detection.
    # Only type detection is delayed; all scope requests use the running backend.
    page.evaluate("""() => {
        const original = window.fetch;
        window.__restoreDetection = () => { window.fetch = original; };
        window.fetch = (input, init) => String(input).endsWith('/detect_prior_types')
            ? Promise.resolve({ok: true, json: () => new Promise(resolve => {
                window.__releaseDetection = type => resolve({types: {Batch: type}});
            })}) : original(input, init);
    }""")

    def scope_for(kind):
        def matches(response):
            if not response.url.endswith("/transfer_trend_scope"):
                return False
            priors = response.request.post_data_json.get("priors", [])
            return any(p["name"] == "Batch" and p["col_type"] == kind for p in priors)
        return matches

    def release(kind):
        page.evaluate("""async kind => {
            window.__releaseDetection(kind);
            delete window.__releaseDetection;
            await new Promise(resolve => setTimeout(resolve, 0));
        }""", kind)

    batch_role = page.locator("#main-table-head th:nth-child(2) .type-toggle")
    with page.expect_response(scope_for("categorical")):
        batch_role.click()  # Feature → Objective.
        batch_role.click()  # Objective → Prior.
    with page.expect_response(scope_for("numerical")):
        release("numerical")
    assert page.locator('.tbo-prior-type-override[data-col="Batch"]').input_value() == "numerical"

    with page.expect_response(scope_for("categorical")):
        for _ in range(3):  # Prior → Feature → Objective → fresh Prior.
            batch_role.click()
    page.locator('[data-tab="tbo-priors-tab"]').click()
    prior_type = page.locator('.tbo-prior-type-override[data-col="Batch"]')
    prior_type.select_option("numerical")
    target = page.locator('.tbo-prior-num-target[data-col="Batch"]')
    target.fill("12")
    target.press("Tab")
    release("categorical")
    assert prior_type.input_value() == "numerical" and target.input_value() == "12"
    page.evaluate("window.__restoreDetection()")


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    fixture = ROOT / ".local" / "sa-report-smoke" / "plotly-2.24.1.min.js"
    if fixture.exists():
        plotly_js = fixture.read_text(encoding="utf-8")
    else:
        from plotly.offline.offline import get_plotlyjs
        plotly_js = get_plotlyjs()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True,executable_path=CHROME)
        try:
            page = browser.new_page(viewport={"width":1440,"height":1050})
            page.set_default_timeout(20000)
            errors = []
            page.on("pageerror",lambda error: errors.append(str(error)))
            page.route("https://cdn.plot.ly/plotly-2.24.1.min.js",lambda route: route.fulfill(
                status=200,content_type="text/javascript",body=plotly_js))
            page.route("https://fonts.googleapis.com/**",lambda route: route.abort())
            assert page.goto(BASE,wait_until="domcontentloaded",timeout=45000).status == 200
            page.wait_for_function("Boolean(window.cedos) && Boolean(window.Plotly)")
            page.evaluate("""() => {
                const newPlot = Plotly.newPlot.bind(Plotly);
                Plotly.newPlot = (target,...args) => {
                    const id = typeof target === 'string' ? target : target?.id;
                    return id === 'pareto-plot' ? Promise.resolve() : newPlot(target,...args);
                };
            }""")
            set_fixture(page)
            check_raw_views(page,"bo")
            check_global_and_auto(page)
            check_transbo_scope(page)
            check_raw_views(page,"tbo")
            check_late_prior_detection(page)
            assert not errors,errors
            print("Objective trends, fixed Global Success, Prior scopes, PNG and CSV downloads verified.")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
