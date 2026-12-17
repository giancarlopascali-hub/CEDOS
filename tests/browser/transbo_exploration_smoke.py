"""Exercise TransBO tweaks and result handling against a running CEDOS server."""

import os
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def install_job_fixture(page):
    result = {
        "suggestions": [{"x": 2.5}],
        "performance": {"yield": {"r2": 0, "mse": 0}},
        "transfer": {
            "algorithm_used": "fixed_noise_gp", "model_rows_used": 3,
            "effective_rows": 2, "total_rows": 3, "combined_weights": [1, 0, 1],
            "weight_stats": {"context": {
                "col_type": "categorical", "target_value": "A", "min": 0, "mean": 0.667,
                "max": 1, "n_eligible": 2, "total_rows": 3,
            }},
            "duplicate_filter": {"rejected": 1, "message": "Skipped an existing experiment."},
        },
    }
    page.route("**/transfer_optimize_submit", lambda route: route.fulfill(
        status=202, json={"job_id": "transbo-smoke", "status": "queued"}))
    page.route("**/job_status/transbo-smoke", lambda route: route.fulfill(json={
        "status": "completed", "phase": "Completed", "percent": 100, "result": result,
    }))
    return result


def manual_and_auto_payloads(page):
    auto = page.evaluate("""async () => {
        const {buildAutoOptimizerPayload} = await import('/static/js/modules/auto_optimizer.js');
        return buildAutoOptimizerPayload('tbo').payload;
    }""")
    with page.expect_request(lambda request: request.url.endswith("/transfer_optimize_submit")) as pending:
        page.locator("#tbo-run-btn").click()
    expect(page.locator("#loading-overlay")).to_be_hidden()
    return pending.value.post_data_json, auto


def main():
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5002").rstrip("/")
    chrome = Path(os.environ.get("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.is_file() else None)
        try:
            page = browser.new_page()
            page_errors = []
            page.on("pageerror", lambda error: page_errors.append(str(error)))
            # The numerical job and chart rendering are outside this UI check.
            page.route("https://cdn.plot.ly/**", lambda route: route.fulfill(
                content_type="text/javascript",
                body="window.Plotly={purge(){},newPlot(){return Promise.resolve()},Plots:{resize(){}}};"))
            page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
            result = install_job_fixture(page)
            dialogs = []

            def record_dialog(dialog):
                dialogs.append(dialog.message)
                dialog.dismiss()

            page.on("dialog", record_dialog)
            page.goto(base, wait_until="domcontentloaded")
            page.locator("#cedos-transbo-toggle").check()
            page.locator('.module-btn[data-module="tbo"]').click()
            page.locator("#file-input").set_input_files({
                "name": "measurements.csv", "mimeType": "text/csv",
                "buffer": b"x,temperature,context,yield\n1,25,A,3\n2,27,B,5\n3,28,A,7\n",
            })
            page.wait_for_function("window.currentData?.length === 3")
            role = page.locator("#main-table-head th:nth-child(3) .type-toggle")
            role.click()
            role.click()
            page.locator('#tbo-module [data-tab="tbo-priors-tab"]').click()
            page.locator('.tbo-prior-cat-select[data-col="context"]').select_option("A")
            tweaks_tab = page.locator('#tbo-module [data-tab="tbo-tweaks-tab"]')
            tweaks_tab.click()
            acq, slider, number = (page.locator(selector) for selector in
                ("#tbo-acq-select", "#tbo-exploration", "#tbo-exploration-number"))
            expect(slider).to_be_disabled()
            expect(number).to_be_disabled()
            validation_toggle = page.locator("#tbo-compute-performance")
            expect(validation_toggle).not_to_be_checked()
            acq.select_option("LCB")
            expect(number).to_be_enabled()
            expect(slider).to_be_enabled()
            slider.click(position={"x": 10, "y": 5})
            assert float(number.input_value()) < 0.5
            number.fill("0.82")
            number.press("Tab")
            expect(slider).to_have_value("0.82")
            slider.press("ArrowLeft")
            expect(number).to_have_value("0.81")

            # A setup CSV import can change the objective count without touching LCB.
            with page.expect_download() as saved:
                page.locator("#tbo-setup-download-btn").click()
            # Multi-objective methods have their own selector and payload contract.
            temperature_role = page.locator("#main-table-head th:nth-child(2) .type-toggle")
            temperature_role.click()
            multi = page.locator("#tbo-mo-method-select")
            expect(acq).to_be_hidden()
            expect(slider).to_be_hidden()
            expect(number).to_be_hidden()
            expect(multi).to_be_visible()
            objectives_tab = page.locator('#tbo-module [data-tab="tbo-objectives-tab"]')
            importance = page.locator('.tbo-obj-importance[data-col="temperature"]')
            objectives_tab.click()
            importance.fill("50")
            importance.press("Tab")
            tweaks_tab.click()
            read_options = "(items) => items.map(item => item.value)"
            options = multi.locator("option").evaluate_all(read_options)
            assert options == page.locator("#bo-mo-method-select option").evaluate_all(read_options)
            assert set(options) == {"auto", "qLogNEHVI", "qLogNParEGO", "scalarized-qLogEI"}
            for method in options:
                multi.select_option(method)
                for payload in manual_and_auto_payloads(page):
                    assert [item["name"] for item in payload["objectives"]] == ["temperature", "yield"]
                    assert payload["priors"][0]["target_value"] == "A"
                    assert payload["tweaks"]["acq_type"] == "EI"
                    assert payload["tweaks"]["multi_objective_method"] == method
                    assert payload["compute_performance"] is False
            multi.select_option("qLogNParEGO")
            objectives_tab.click()
            importance.fill("65")
            importance.press("Tab")
            tweaks_tab.click()
            expect(multi.locator('option[value="qLogNParEGO"]')).to_be_disabled()
            expect(multi).to_have_value("auto")
            page.locator("#tbo-setup-upload-input").set_input_files({
                "name": "settings.csv", "mimeType": "text/csv",
                "buffer": saved.value.path().read_bytes(),
            })
            page.locator("#setup-import-apply").click()
            expect(page.locator("#tbo-setup-csv-status")).to_contain_text("Applied")
            expect(multi).to_be_hidden()
            expect(acq).to_have_value("LCB")
            expect(number).to_be_enabled()
            temperature_role.click()
            expect(number).to_be_hidden()
            page.locator('#tbo-module [data-tab="tbo-objectives-tab"]').click()
            page.locator('.tbo-obj-inc[data-col="temperature"]').uncheck()
            tweaks_tab.click()
            expect(number).to_be_enabled()
            acq.select_option("EI")
            expect(slider).to_be_disabled()
            acq.select_option("LCB")
            expect(slider).to_be_enabled()
            expect(slider).to_have_value("0.81")

            # Editing a different column's role must preserve the excluded objective.
            role.click()  # context moves from Prior back to Feature
            expect(number).to_be_enabled()
            role.click()
            role.click()
            page.locator('#tbo-module [data-tab="tbo-priors-tab"]').click()
            page.locator('.tbo-prior-cat-select[data-col="context"]').select_option("A")
            tweaks_tab.click()
            expect(number).to_be_enabled()
            avoid_reval = page.locator("#tbo-avoid-reval-toggle")
            expect(avoid_reval).to_be_enabled()
            expect(avoid_reval).not_to_be_checked()
            avoid_reval.check()
            validation_toggle.check()
            result["transfer"]["predictive_validation"] = {
                "yield": {"r2": -0.32, "status": "Poor", "folds": 5},
            }

            for payload in manual_and_auto_payloads(page):
                assert [item["name"] for item in payload["objectives"]] == ["yield"]
                assert payload["priors"][0]["target_value"] == "A"
                assert payload["tweaks"]["acq_type"] == "LCB"
                assert payload["tweaks"]["multi_objective_method"] == "auto"
                assert payload["tweaks"]["exploration"] == 0.81
                assert payload["tweaks"]["avoid_reval"] is True
                assert payload["compute_performance"] is True

            expect(page.locator("#tbo-results-body .tbo-feat-cell")).to_have_text("2.5")
            expect(page.locator("#tbo-duplicate-warning")).to_have_text("Skipped an existing experiment.")
            expect(page.locator("#tbo-diagnostics-panel")).to_contain_text("Eligible Prior Rows")
            metrics = page.locator("#tbo-performance-container tbody td")
            expect(metrics.nth(0)).to_have_text("yield")
            expect(metrics.nth(1)).to_have_text("0.000")
            expect(metrics.nth(2)).to_have_text("0.0000")
            validation = page.locator("#tbo-validation-container")
            expect(validation).to_contain_text("Validation R²")
            expect(validation).to_contain_text("-0.32")
            validation_toggle.uncheck()
            del result["transfer"]["predictive_validation"]

            # Missing fit statistics must still leave a usable suggestion.
            result["performance"]["yield"] = {"r2": None, "mse": None}
            result["transfer"].update(
                proposal_method="sobol_fallback",
                proposal_warning="The acquisition optimizer could not rank this batch. "
                                 "These proposals are exploratory Sobol samples.",
            )
            page.locator("#tbo-run-btn").click()
            expect(metrics.nth(1)).to_have_text("Unavailable")
            expect(metrics.nth(2)).to_have_text("Unavailable")
            expect(metrics.nth(3)).to_have_text("Unavailable")
            expect(validation).not_to_contain_text("-0.32")
            expect(page.locator("#tbo-cold-start-banner")).to_be_visible()
            expect(page.locator("#tbo-cold-start-banner")).to_contain_text("exploratory Sobol samples")
            assert not any(message.startswith("Error:") for message in dialogs), dialogs
            page.locator('#tbo-results-body .tbo-obj-cell[data-col="yield"]').fill("8")
            with page.expect_download() as exported:
                page.locator("#tbo-export-btn").click()
            assert "2.5,8,A" in exported.value.path().read_text(encoding="utf-8-sig")
            page.locator("#tbo-commit-suggestions-btn").click()
            page.wait_for_function("window.currentData.length === 4")
            assert page.evaluate("window.currentData.at(-1)") == ["2.5", "", "A", "8"]

            # Without a Prior, TransBO returns standard BO validation metrics.
            role.click()
            expect(slider).to_be_enabled()
            validation_toggle.check()
            result["suggestions"] = [{"x": 1.5, "context": "B"}]
            result["transfer"] = {"algorithm_used": "standard_bo", "total_rows": 4}
            result["performance"] = {"yield": {
                "r2": None, "status": "Unavailable",
                "message": "Optional validation budget was reached.",
            }}
            with page.expect_request(lambda request: request.url.endswith("/transfer_optimize_submit")) as pending:
                page.locator("#tbo-run-btn").click()
            assert pending.value.post_data_json["priors"] == []
            expect(validation).to_contain_text("Validation R²")
            expect(validation).to_contain_text("Unavailable")
            expect(page.locator("#tbo-cold-start-banner")).to_be_hidden()
            expect(page.locator("#tbo-results-body .tbo-feat-cell").first).to_have_text("1.5")

            # The standard BO fallback accepts the selected multi-objective method.
            page.locator('#tbo-module [data-tab="tbo-objectives-tab"]').click()
            page.locator('.tbo-obj-inc[data-col="temperature"]').check()
            tweaks_tab.click()
            expect(acq).to_be_hidden()
            expect(number).to_be_hidden()
            expect(multi).to_be_visible()
            multi.select_option("qLogNEHVI")
            for payload in manual_and_auto_payloads(page):
                assert len(payload["objectives"]) == 2
                assert payload["priors"] == []
                assert payload["tweaks"]["acq_type"] == "EI"
                assert payload["tweaks"]["multi_objective_method"] == "qLogNEHVI"
            assert not any(message.startswith("Error:") for message in dialogs), dialogs
            assert not page_errors, page_errors
            print("TransBO tweaks, setup import, manual and Auto requests, fit metrics, "
                  "CSV export, and committing a measurement passed.")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
