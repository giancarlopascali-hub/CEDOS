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
