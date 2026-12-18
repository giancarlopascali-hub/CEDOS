"""Exercise surface and prior-weight CSV downloads with real Plotly and synthetic fit results."""
import csv
import os
from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright
from plotly.offline.offline import get_plotlyjs


def read_csv(page, selector):
    with page.expect_download() as download:
        page.locator(selector).click()
    with download.value.path().open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def hold_surface_submission(page):
    # The server accepted a surface, but its acknowledgement hasn't reached the UI.
    # A replacement must wait until that job can be cancelled by its server ID.
    page.evaluate("""() => {
        const fetch = window.fetch;
        delete window.releaseSurfaceSubmit;
        window.fetch = async (url, options) => {
            if (!String(url).endsWith('/transfer_surface_submit')) return fetch(url, options);
            window.fetch = fetch;
            const response = await fetch(url, options);
            return new Promise(resolve => { window.releaseSurfaceSubmit = () => resolve(response); });
        };
    }""")


def check_superseded_submission(page, requests):
    hold_surface_submission(page)
    cancelled = []
    def cancel(route):
        cancelled.append(route.request.url.split('/')[-1])
        route.fulfill(json={"status": "cancelled"})
    page.route("**/job_cancel/surface-export-*", cancel)
    before = len(requests)
    page.locator("#tbo-surf-res").select_option("20")
    page.wait_for_function("typeof window.releaseSurfaceSubmit === 'function'")
    fixed = page.locator(".tbo-surf-fixed[data-feat=extra]")
    fixed.fill("16")
    fixed.fill("17")
    page.wait_for_timeout(600)
    assert len(requests) == before + 1
    page.evaluate("window.releaseSurfaceSubmit()")
    expect(page.locator("#tbo-surface-csv")).to_be_enabled(timeout=30000)
    assert cancelled == [f"surface-export-{before}"], cancelled
    assert len(requests) == before + 2
    latest = requests[f"surface-export-{before + 1}"]
    assert latest["resolution"] == 20 and latest["fixed_values"]["extra"] == 17
    assert fixed.evaluate("el => el === document.activeElement")
    fixed.press("Tab")
    page.wait_for_timeout(600)
    assert len(requests) == before + 2


def check_manual_priority(page, requests):
    for action, endpoint in [('run', 'transfer_optimize_submit'), ('estimate', 'transfer_estimate_submit')]:
        order = []
        def cancel(route):
            order.append('cancel')
            route.fulfill(json={"status": "cancelled"})
        def submit(route):
            order.append('submit')
            route.fulfill(status=202, json={'job_id': 'priority-manual', 'status': 'queued'})
        page.route("**/job_cancel/surface-export-*", cancel)
        page.route('**/' + endpoint, submit)
        page.route('**/job_status/priority-manual', lambda route: route.fulfill(json={
            'status': 'completed', 'result': {'exhausted': True, 'results': {}}
        }))
        hold_surface_submission(page)
        before = len(requests)
        page.locator("#tbo-surf-update-btn").click()
        page.wait_for_function("typeof window.releaseSurfaceSubmit === 'function'")
        if action == 'run':
            page.locator('#tbo-run-btn').click()
        else:
            page.evaluate("""async () => {
                const {runTransferBOEstimate} = await import('/static/js/modules/tbo.js');
                void runTransferBOEstimate();
            }""")
        page.wait_for_timeout(400)
        assert not order, order
        page.evaluate("window.releaseSurfaceSubmit()")
        expect(page.locator("#tbo-surface-csv")).to_be_enabled(timeout=30000)
        assert order == ['cancel', 'submit'], order
        assert len(requests) == before + 2
        page.unroute("**/job_cancel/surface-export-*", cancel)
        page.unroute('**/' + endpoint, submit)
        page.unroute('**/job_status/priority-manual')


def run(base):
    with sync_playwright() as playwright:
        chrome = Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.is_file() else None)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("https://cdn.plot.ly/**", lambda route: route.fulfill(
            content_type="text/javascript", body=get_plotlyjs()))
        page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
        requests = {}

        def submit(route):
            job = f"surface-export-{len(requests)}"
            requests[job] = route.request.post_data_json
            route.fulfill(status=202, json={"job_id": job, "status": "queued"})

        def complete(route):
            settings = requests[route.request.url.split("/")[-1]]
            x, y, color = (settings[key] for key in ("x_feat", "y_feat", "color_obj"))
            z = settings.get("z_axis", color)
            result = dict(
                x=[2, 4], y=[3, 5], z=[[1, 2], [3, 4]], color=[[10, 20], [30, 40]],
                x_feat=x, y_feat=y, z_axis=z, color_obj=color, x_label=x, y_label=y,
                z_label=z, color_label=color, slice_targets={"extra": "15"},
                experiments=[
                    dict(exp_id=1, x=2, y=3, z=15, color=7, in_slice=True, conditions="extra=15", weight=0.45),
                    dict(exp_id=2, x=4, y=5, z=16, color=8, in_slice=False, conditions="extra=16", weight=0.31),
                ],
            )
            route.fulfill(json={"status": "completed", "phase": "Completed", "result": result})

        page.route("**/*surface_submit", submit)
        page.route("**/job_status/surface-export-*", complete)
        page.goto(base, wait_until="domcontentloaded")
        page.wait_for_function("window.cedos && window.Plotly")
        page.locator('.module-btn[data-module="bo"]').click()
        page.locator("#file-input").set_input_files({
            "name": "surface.csv", "mimeType": "text/csv",
            "buffer": b"x,y,extra,context,score\n2,3,15,A,7\n4,5,16,B,8\n3,4,15,A,9\n",
        })
        page.wait_for_function("window.currentData?.length === 3")
        for module in ("bo", "tbo"):
            if module == "tbo":
                page.locator("#cedos-transbo-toggle").check()
                page.locator('.module-btn[data-module="tbo"]').click()
                role = page.locator("#main-table-head th:nth-child(4) .type-toggle")
                role.click()
                role.click()
                page.locator('#tbo-module [data-tab="tbo-priors-tab"]').click()
                page.locator('.tbo-prior-cat-select[data-col="context"]').select_option("A")
            select = page.locator(f"#{module}-vis-type-select")
            button = page.locator(f"#{module}-surface-csv")
            for view, controls in (("contour", "contour"), ("surface", "surf")):
                select.select_option(view)
                expect(button).to_be_enabled(timeout=30000)
                if view == "surface":
                    page.locator(f"#{module}-surf-z").select_option("extra")
                    expect(button).to_be_enabled(timeout=30000)
                page.locator(f".{module}-{controls}-fixed[data-feat=extra]").fill("15")
                expect(button).to_be_disabled()
                page.locator(f"#{module}-{controls}-update-btn").click()
                expect(button).to_be_enabled(timeout=30000)
                rows = read_csv(page, f"#{module}-surface-csv")
                predictions = [r for r in rows if r["Record type"] == "Prediction"]
                assert len(predictions) == 4
                assert predictions[-1]["X: x"] == "4" and predictions[-1]["Y: y"] == "5"
                if view == "surface":
                    assert predictions[-1]["Z: extra"] == "4" and predictions[-1]["Color: score"] == "40"
                else:
                    assert predictions[-1]["Color: score"] == "4"
                settings = {r["Setting"]: r["Setting value"] for r in rows if r["Record type"] == "Setting"}
                assert settings["Fixed: extra"] == settings["Overlay slice: extra"] == "15"
                if module == "tbo":
                    assert '"A"' in settings["Prior: context"]
                    assert [r["Transfer weight"] for r in rows if r["Record type"] == "Experiment"] == ["0.45", "0.31"]
                page.evaluate("""id => Plotly.restyle(id, {visible:'legendonly'}, [2])""", f"{module}-{view}-plot")
                visible = read_csv(page, f"#{module}-surface-csv")
                assert [r["Experiment ID"] for r in visible if r["Record type"] == "Experiment"] == ["1"]
            if module == "tbo":
                check_superseded_submission(page, requests)
                check_manual_priority(page, requests)
            select.select_option("trend")
            expect(button).to_be_hidden()

        page.evaluate("""async () => {
            const {renderTransferDiagnostics} = await import('/static/js/modules/tbo.js');
            document.getElementById('tbo-results-section').classList.remove('hidden');
            renderTransferDiagnostics({combined_weights:[0.1234,0], source_labels:['Row 8','Row 10'],
                prior_combine_rule:'multiply'});
        }""")
        weights = read_csv(page, "#tbo-weight-csv")
        assert [(r["Dataset row"], r["Combined prior relevance"]) for r in weights] == [
            ("Row 8", "0.1234"), ("Row 10", "0")]
        page.evaluate("""async () => (await import('/static/js/modules/tbo.js'))
            .renderTransferDiagnostics({algorithm_used:'standard_bo'})""")
        expect(page.locator("#tbo-weight-csv")).to_be_hidden()
        assert not errors, errors
        browser.close()
        print("BO/TransBO contour, surface, overlay visibility, slice changes and prior weight CSV checks passed.")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5097")
