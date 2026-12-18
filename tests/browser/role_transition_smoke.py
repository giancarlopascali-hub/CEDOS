"""Check the CEDOS Prior/Feature role transition in a live browser.

Run against a local server: python tests/browser/role_transition_smoke.py URL
"""

from pathlib import Path
import sys

from playwright.sync_api import expect, sync_playwright


BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5002").rstrip("/")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

def check_sa_prior_features(page, context_role, original_data):
    batch_role = page.locator("#main-table-head th:nth-child(3) .type-toggle")
    batch_role.click()
    batch_role.click()
    numeric_target = page.locator('.tbo-prior-num-target[data-col="batch"]')
    numeric_target.fill("2")
    numeric_target.press("Tab")
    tolerance = page.locator('.tbo-prior-tolerance-number[data-col="batch"]')
    tolerance.fill("1")
    tolerance.press("Tab")
    priors = page.evaluate("JSON.stringify(window.priorConfigs)")

    def open_module(name):
        page.locator(f'.module-btn[data-module="{name}"]').click()

    def expect_feature(role):
        expect(role.locator(".active")).to_have_text("F")
        expect(role.locator(".role-p")).to_have_count(0)

    open_module("sa")
    expect_feature(context_role)
    expect_feature(batch_role)
    category_selector = page.locator('.sa-f-type[data-col="context"]')
    number_selector = page.locator('.sa-f-type[data-col="batch"]')
    expect(category_selector).to_have_value("categorical")
    expect(number_selector).to_have_value("continuous")
    number_selector.select_option("discrete")

    def run_sa(expected_features):
        with page.expect_request("**/sa_submit") as sent:
            page.locator("#sa-run-btn").click()
        payload = sent.value.post_data_json
        assert {f["name"]: f["type"] for f in payload["features"]} == expected_features
        assert payload["data"] == original_data
        assert "priors" not in payload
        expect(page.locator("#sa-run-btn")).to_be_enabled(timeout=120000)
        expect(page.locator("#sa-results-container")).to_be_visible(timeout=120000)
        axes = page.locator("#sa-parcoords-container").evaluate("p => p.data[0].dimensions.map(d => d.label)")
        assert axes == [*expected_features, "y"], axes

    all_features = {"temperature": "continuous", "context": "categorical", "batch": "discrete"}
    run_sa(all_features)
    page.locator('.sa-est-input[data-col="temperature"]').fill("24")
    page.locator('.sa-est-input[data-col="context"]').select_option("B")
    page.locator('.sa-est-input[data-col="batch"]').fill("3")
    with page.expect_request("**/sa_estimate_submit") as sent:
        page.locator("#sa-estimate-btn").click()
    payload = sent.value.post_data_json
    assert {f["name"]: f["type"] for f in payload["features"]} == all_features
    assert payload["inputs"] == {"temperature": 24, "context": "B", "batch": 3}
    expect(page.locator("#sa-estimate-results")).to_contain_text("Predictions", timeout=120000)

    include = page.locator('.sa-f-include[data-col="context"]')
    include.uncheck()
    run_sa({"temperature": "continuous", "batch": "discrete"})
    page.locator("#cedos-auto-toggle").check()
    open_module("auto")
    expect_feature(context_role)
    expect_feature(batch_role)
    adapter = page.evaluate("""async () =>
        (await import('/static/js/modules/auto_optimizer.js')).buildAutoOptimizerPayload('tbo')""")
    assert adapter["featureNames"] == ["temperature"]
    optimizer_priors = {p["name"]: p for p in adapter["payload"]["priors"]}
    assert optimizer_priors["context"]["target_value"] == "A"
    assert float(optimizer_priors["batch"]["target_value"]) == 2 and optimizer_priors["batch"]["tolerance"] == 1
    open_module("doe")
    expect(page.locator("#data-section")).to_be_hidden()
    open_module("tbo")
    expect(context_role.locator(".active")).to_have_text("P")
    expect(batch_role.locator(".active")).to_have_text("P")
    assert page.evaluate("JSON.stringify(window.priorConfigs)") == priors
    open_module("sa")
    expect(include).not_to_be_checked()
    expect(number_selector).to_have_value("discrete")
    include.check()

    # Explicitly recategorizing a displayed SA feature must follow F → O.
    batch_role.click()
    expect(batch_role.locator(".active")).to_have_text("O")
    expect(page.locator('.sa-o-type[data-col="batch"]')).to_have_count(1)
    open_module("tbo")
    expect(batch_role.locator(".active")).to_have_text("O")
    assert page.evaluate("!window.priorConfigs.batch")
    assert page.evaluate("window.priorConfigs.context.target_value") == "A"


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=CHROME)
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
        bundle = Path(__file__).resolve().parents[2] / ".local/sa-report-smoke/plotly-2.24.1.min.js"
        if bundle.is_file():
            page.route("https://cdn.plot.ly/**", lambda route: route.fulfill(path=bundle, content_type="text/javascript"))
        response = page.goto(BASE, wait_until="domcontentloaded", timeout=45000)
        assert response.status == 200
        page.wait_for_function("Boolean(window.cedos)")
        rows = [f"{20+i},{'A' if i%2 == 0 else 'B'},{i%3+1},{2*i+i%3+i%2}" for i in range(18)]
        page.locator("#file-input").set_input_files({
            "name": "roles.csv", "mimeType": "text/csv",
            "buffer": ("temperature,context,batch,y\n" + "\n".join(rows)).encode(),
        })
        page.wait_for_function("window.currentData?.length === 18")
        data_before = page.evaluate("JSON.stringify(window.currentData)")

        page.locator("#cedos-transbo-toggle").check()
        page.locator('.module-btn[data-module="tbo"]').click()
        role = page.locator("#main-table-head th:nth-child(2) .type-toggle")
        role.click()  # Feature to Objective.
        role.click()  # Objective to Prior.
        page.wait_for_function("window.columnRoles.context === 'prior'")
        page.locator('#tbo-module .tab-btn[data-tab="tbo-priors-tab"]').click()
        page.locator('.tbo-prior-cat-select[data-col="context"]').select_option("A")
        assert page.evaluate("window.priorConfigs.context.target_value") == "A"
        check_sa_prior_features(page, role, page.evaluate("window.currentData"))
        objective_before = page.evaluate("JSON.stringify(window.objectiveConfigs.y)")

        page.locator("#cedos-transbo-toggle").uncheck()
        assert page.evaluate("window.currentModule") == "bo"
        assert page.evaluate("window.columnRoles.context") == "feature"
        bo_feature = page.evaluate("window.boFeatureConfigs.context")
        assert bo_feature["type"] == "categorical", bo_feature
        assert bo_feature["choices"] == ["A", "B"], bo_feature
        page.locator('.module-btn[data-module="sa"]').click()
        expect(page.locator('.sa-f-type[data-col="context"]')).to_have_value("categorical")
        page.locator('.module-btn[data-module="bo"]').click()
        assert page.evaluate("window.priorConfigs.context === undefined")
        assert page.evaluate("JSON.stringify(window.currentData)") == data_before
        assert page.evaluate("JSON.stringify(window.objectiveConfigs.y)") == objective_before

        page.locator("#cedos-transbo-toggle").check()
        assert page.evaluate("window.columnRoles.context") == "prior"
        assert page.evaluate("window.priorConfigs.context.target_value") == "A"

        # A BO configuration edit is deliberate and should keep the column F.
        page.locator("#cedos-transbo-toggle").uncheck()
        range_input = page.locator('.bo-f-range[data-col="context"]')
        range_input.fill("A, B, C")
        range_input.press("Tab")
        assert page.evaluate("window.boFeatureConfigs.context.range") == "A, B, C"
        page.locator("#cedos-transbo-toggle").check()
        assert page.evaluate("window.columnRoles.context") == "feature"
        assert page.evaluate("window.boFeatureConfigs.context.range") == "A, B, C"

        # An explicit role change in BO should also remain untouched.
        role.click()  # Feature to Objective in TransBO.
        role.click()  # Objective to Prior in TransBO.
        page.wait_for_function("window.columnRoles.context === 'prior'")
        page.locator("#cedos-transbo-toggle").uncheck()
        role.click()  # Feature to Objective in BO.
        assert page.evaluate("window.columnRoles.context") == "objective"
        page.locator("#cedos-transbo-toggle").check()
        assert page.evaluate("window.columnRoles.context") == "objective"
        assert not errors, errors
        browser.close()
    print("PASS: TransBO Priors project to SA and Auto features, real SA analysis and estimation honor the setup, and BO role transitions preserve deliberate edits.")


if __name__ == "__main__":
    main()
