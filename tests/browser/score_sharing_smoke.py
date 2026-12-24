"""Exercise a single frozen baseline across real CEDOS requests on a local server."""

from playwright.sync_api import sync_playwright

from auto_smoke import CHROME, make_page


def main():
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, executable_path=CHROME)
        try:
            page, errors = make_page(browser)
            requests = {}

            def capture(req):
                path = req.url.rsplit("/", 1)[-1]
                if path in {"estimate_bo", "transfer_estimate_submit", "sa_submit", "sa_estimate_submit"}:
                    requests[path] = req.post_data_json["tweaks"]["score_reference"]

            page.on("request", capture)
            page.on("dialog", lambda dialog: (errors.append(dialog.message), dialog.dismiss()))
            page.evaluate("""() => {
                window.currentColumns = ['x', 'yield', 'temperature'];
                window.currentData = [[0, 10, 8], [1, 20, 9]];
                window.columnRoles = {x:'feature', yield:'objective', temperature:'objective'};
                window.boFeatureConfigs = {x:{type:'continuous',range:'[0,10]',included:true}};
                window.saFeatureConfigs = {x:{type:'continuous',included:true}};
                window.objectiveConfigs = {
                    yield:{type:'maximize', importance:60, included:true},
                    temperature:{type:'target', target:10, importance:40, included:true}
                };
                window.cedos.notifyDatasetMutation('Dataset uploaded');
                window.switchModule('bo');
            }""")
            page.wait_for_function("window.getBestScoreAndLabel().display === '80.00%'")
            page.evaluate("""() => {
                window.currentData.push([2,30,10], [3,40,11], [4,50,12], [5,60,'']);
                window.cedos.notifyDatasetMutation('Auto merged measured results');
                window.renderSetup();
            }""")
            page.wait_for_function("window.getBestScoreAndLabel().display === '240.00%'")
            for module, render, estimate in (("bo", "renderBOEstimator", "runBOEstimate"),
                                             ("tbo", "renderTBOEstimator", "runTransferBOEstimate"),
                                             ("sa", "runSA", "runEstimate")):
                page.evaluate("""async ([name, render, estimate]) => {
                    if (name === 'tbo') window.cedos.setTransBOEnabled(true);
                    window.switchModule(name);
                    const api = await import('/static/js/modules/' + name + '.js');
                    if (name === 'sa') document.getElementById('sa-model-select').value='linear';
                    await api[render]();
                    const input = document.querySelector('.' + name + '-est-input[data-col="x"]');
                    if (!input) throw new Error('Missing estimator input for ' + name);
                    input.value='3';
                    await api[estimate]();
                }""", [module, render, estimate])
                result = page.locator(f"#{module}-estimate-results").text_content()
                assert "Global Success" in result and "Unavailable" not in result, (result, errors)
                print(module, result.strip().splitlines()[0], flush=True)
            assert set(requests) == {"estimate_bo", "transfer_estimate_submit", "sa_submit", "sa_estimate_submit"}
            assert all(ref == requests["estimate_bo"] for ref in requests.values()), requests
            assert requests["sa_submit"]["baselineRowCount"] == 2
            assert page.evaluate("window.lastSAResult.metadata.complete_scored_rows") == 5
            assert "200.00%" in result, result
            assert not errors, errors
            print("PASS All estimators, SA and Auto retained the same reference after four new rows.")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
