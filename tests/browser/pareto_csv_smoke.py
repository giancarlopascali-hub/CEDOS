"""Verify the BO Pareto exports with real Plotly traces and browser downloads."""

import csv
from pathlib import Path
import sys

from playwright.sync_api import sync_playwright
from plotly.offline.offline import get_plotlyjs


def main(base):
    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None,
                                             args=["--enable-unsafe-swiftshader"])
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        bundle = Path(__file__).resolve().parents[2] / ".local" / "sa-report-smoke" / "plotly-2.24.1.min.js"
        plotly_js = bundle.read_text(encoding="utf-8") if bundle.exists() else get_plotlyjs()
        page.route("https://cdn.plot.ly/plotly-*.min.js", lambda route: route.fulfill(
            status=200, content_type="text/javascript", body=plotly_js))
        page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
        page.goto(base, wait_until="domcontentloaded")
        page.wait_for_function("window.cedos && window.Plotly")
        page.locator('.module-btn[data-module="bo"]').click()
        page.evaluate("""async () => {
            const { renderParetoPlot } = await import('/static/js/modules/bo.js');
            window.showObjectives = async count => {
                ['Yield', 'Ratio', 'Cost', 'Time', 'Unused'].forEach((col, i) => {
                    window.objectiveConfigs[col].included = i < count;
                });
                await renderParetoPlot();
            };
            window.currentColumns = ['Condition', 'Yield', 'Ratio', 'Cost', 'Time', 'Unused'];
            window.columnRoles = {Condition: 'feature', Yield: 'objective', Ratio: 'objective',
                                  Cost: 'objective', Time: 'objective', Unused: 'objective'};
            window.objectiveConfigs = {Yield: {type: 'maximize'}, Ratio: {type: 'target', target: 10},
                Cost: {type: 'minimize'}, Time: {type: 'minimize'}, Unused: {type: 'maximize'}};
            window.currentData = [
                ['pending', '', 10, 0, 0, 188], ['winner, "A"', 90, 11, 1, 1, 1],
                ['dominated', 86, 6, 3, 2, 200], ['partial', 95, 2, '', 0, 300]];
            await window.showObjectives(2);
        }""")
        button = page.locator("#pareto-export-btn")

        def download():
            with page.expect_download() as download_info:
                button.click()
            with download_info.value.path().open(encoding="utf-8-sig", newline="") as handle:
                return list(csv.reader(handle))

        two = download()
        assert two[0] == ["Experiment", "Pareto status", "X — Yield (Max)", "Y — Dist. to 10 (Ratio)",
                          "Raw: Condition", "Raw: Yield", "Raw: Ratio"], two
        assert two[1:] == [
            ["3", "Dominated", "86", "4", "dominated", "86", "6"],
            ["2", "Pareto Optimal", "90", "1", 'winner, "A"', "90", "11"],
            ["4", "Pareto Optimal", "95", "8", "partial", "95", "2"],
        ], two
        page.evaluate("Plotly.restyle('pareto-plot', {visible: 'legendonly'}, [0])")
        assert download() == [two[0], *two[2:]]

        page.evaluate("window.showObjectives(3)")
        three = download()
        assert three[0][4] == "Z — Cost (Min)"
        assert [row[:5] for row in three[1:]] == [
            ["3", "Dominated", "86", "4", "3"], ["2", "Pareto Optimal", "90", "1", "1"]]
        page.evaluate("window.showObjectives(4)")
        table = page.locator("#pareto-table tr").evaluate_all(
            "rows => rows.map(row => Array.from(row.cells, cell => cell.textContent))")
        assert table == download() == [
            ["Condition", "Yield", "Ratio", "Cost", "Time", "Unused"],
            ['winner, "A"', "90", "11", "1", "1", "1"],
        ]
        page.evaluate("window.showObjectives(1)")
        assert button.is_disabled() and button.is_hidden()
        assert not errors, errors
        browser.close()
    print("BO Pareto 2D/3D coordinates, legend visibility and table exports verified.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5097")
