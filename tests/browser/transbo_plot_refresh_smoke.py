"""Change TransBO conditions on the active tab and check the drawn fit and its CSV.

Run against a CEDOS server. Each mock fit encodes its submitted job number in
the grid, so an earlier drawing or CSV cannot satisfy the assertions.
"""
import csv
import json
from pathlib import Path
import sys

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect, sync_playwright


def main(base):
    with sync_playwright() as playwright:
        chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        bundle = Path(__file__).resolve().parents[2] / ".local/sa-report-smoke/plotly-2.24.1.min.js"
        if bundle.exists():
            plotly_js = bundle.read_text(encoding="utf-8")
        else:
            from plotly.offline.offline import get_plotlyjs
            plotly_js = get_plotlyjs()
        page.route("https://cdn.plot.ly/**", lambda r: r.fulfill(content_type="text/javascript", body=plotly_js))
        page.route("https://fonts.googleapis.com/**", lambda r: r.abort())
        submitted = []

        def submit(route):
            submitted.append(route.request.post_data_json)
            route.fulfill(status=202, json={"job_id": f"refresh-{len(submitted)}", "status": "queued"})

        def complete(route):
            job = int(route.request.url.rsplit("-", 1)[1])
            payload = submitted[job - 1]
            result = dict(x=[1, 2], y=[2, 4], z=[[job, job], [job, job]], color=[[job, job], [job, job]],
                          x_label=payload["x_feat"], y_label=payload["y_feat"], color_label=payload["color_obj"],
                          z_label=payload.get("z_axis", payload["color_obj"]), experiments=[])
            route.fulfill(json={"status": "completed", "phase": "Completed", "result": result})

        page.route("**/transfer_surface_submit", submit)
        page.route("**/job_status/refresh-*", complete)
        page.route("**/job_cancel/refresh-*", lambda r: r.fulfill(json={"status": "cancelled"}))
        page.goto(base, wait_until="domcontentloaded")
        page.wait_for_function("window.Plotly && window.cedos")
        page.locator("#cedos-transbo-toggle").check()
        page.locator('.module-btn[data-module="tbo"]').click()
        page.locator("#file-input").set_input_files({
            "name": "conditions.csv", "mimeType": "text/csv",
            "buffer": b"x,y,extra,context,score\n1,2,11,A,5\n2,3,12,B,6\n3,4,13,A,7\n4,5,14,B,8\n",
        })
        page.wait_for_function("window.currentData?.length === 4")
        view = page.locator("#tbo-vis-type-select")
        button = page.locator("#tbo-surface-csv")
        view.select_option("contour")
        expect(page.locator("#tbo-vis-controls")).to_contain_text("Prior")
        role = page.locator("#main-table-head th:nth-child(4) .type-toggle")
        role.click()
        role.click()
        page.wait_for_function("window.columnRoles.context === 'prior'")

        def tab(name):
            page.locator(f'#tbo-module [data-tab="tbo-{name}-tab"]').click()

        def fresh(previous, view_name):
            # Read the completed drawing as well as the enabled state. A queued
            # job, an old CSV button or a stale response is insufficient.
            selector = f"#tbo-{view_name}-plot"
            try:
                page.wait_for_function("""([selector, after]) => {
                    const trace = document.querySelector(selector)?.data?.[0];
                    return window.currentModule === 'tbo' && trace?.z?.[0]?.[0] > after
                        && !document.getElementById('tbo-surface-csv').disabled;
                }""", arg=[selector, previous], timeout=20000)
            except PlaywrightTimeoutError as error:
                message = page.locator(selector).text_content()[:200]
                raise AssertionError(f"{view_name} did not refresh after job {previous}; "
                                     f"{len(submitted)} submitted. Plot text: {message}") from error
            marker = page.locator(selector).evaluate("plot => plot.data[0].z[0][0]")
            with page.expect_download() as event:
                button.click()
            with event.value.path().open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            predictions = [r for r in rows if r["Record type"] == "Prediction"]
            assert len(predictions) == 4 and float(predictions[0]["Color: score"]) == marker
            return submitted[marker - 1], {r["Setting"]: r["Setting value"] for r in rows if r["Record type"] == "Setting"}

        tab("priors")
        target = page.locator('.tbo-prior-cat-select[data-col="context"]')
        n = len(submitted)
        target.select_option("B")
        fit, settings = fresh(n, "contour")
        assert fit["priors"][0]["target_value"] == json.loads(settings["Prior: context"])["target_value"] == "B"
        n = len(submitted)
        page.locator("#tbo-contour-x").select_option("extra")
        fit, _ = fresh(n, "contour")
        assert fit["x_feat"] == "extra"
        fixed = page.locator('.tbo-contour-fixed[data-feat="x"]')
        n = len(submitted)
        fixed.fill("1.75")
        fit, settings = fresh(n, "contour")
        assert fit["fixed_values"]["x"] == 1.75 and settings["Fixed: x"] == "1.75"
        n = len(submitted)
        resolution = page.locator("#tbo-contour-res")
        resolution.press("End")
        fit, settings = fresh(n, "contour")
        assert str(fit["resolution"]) == settings["Grid resolution"] == resolution.input_value()
        n = len(submitted)
        target.press("ArrowUp")
        expect(target).to_have_value("A")
        fit, settings = fresh(n, "contour")
        assert fit["x_feat"] == "extra" and json.loads(settings["Prior: context"])["target_value"] == "A"
        assert fit["fixed_values"]["x"] == 1.75 and str(fit["resolution"]) == resolution.input_value()

        n = len(submitted)
        view.select_option("surface")
        fresh(n, "surface")
        tab("features")
        def included(col):
            return page.locator(f'.tbo-feat-inc[data-col="{col}"]')
        n = len(submitted)
        included("extra").uncheck()
        fit, _ = fresh(n, "surface")
        assert {feature["name"] for feature in fit["features"]} == {"x", "y", "context"}
        included("y").uncheck()
        expect(page.locator("#tbo-vis-controls")).to_contain_text("at least 2")
        expect(button).to_be_disabled()
        n = len(submitted)
        included("y").check()
        fresh(n, "surface")
        tab("tweaks")
        kernel = page.locator("#tbo-kernel-select")
        choice = next(v for v in kernel.locator("option").evaluate_all("options => options.map(o => o.value)")
                      if v != kernel.input_value())
        n = len(submitted)
        kernel.select_option(choice)
        fit, settings = fresh(n, "surface")
        assert fit["tweaks"]["kernel"] == settings["Kernel"] == choice

        # Simulate an already-completed response arriving after another view has drawn.
        page.evaluate("""() => {
            const original = window.fetch;
            let hold = true;
            window.fetch = (url, options) => {
                if (hold && String(url).includes('/job_status/refresh-')) {
                    hold = false;
                    return new Promise(resolve => window.releaseOldFit = async () => {
                        resolve(await original(url, {...options, signal: undefined}));
                        window.fetch = original;
                    });
                }
                return original(url, options);
            };
        }""")
        page.locator("#tbo-surf-update-btn").click()
        page.wait_for_function("typeof window.releaseOldFit === 'function'")
        n = len(submitted)
        view.select_option("contour")
        fresh(n, "contour")
        drawn = page.locator("#tbo-contour-plot").evaluate("plot => plot.data[0].z[0][0]")
        page.evaluate("""async () => {
            await window.releaseOldFit();
            await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
        }""")
        assert page.locator("#tbo-contour-plot").evaluate("plot => plot.data[0].z[0][0]") == drawn
        fresh(drawn - 1, "contour")
        assert not errors, errors
        print("TransBO refreshed on prior, axis, slice, resolution, feature and kernel edits. CSVs matched, including after a late fit.")
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5097")
