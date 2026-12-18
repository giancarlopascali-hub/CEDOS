"""Round-trip SA feature settings for a column that TransBO uses as a Prior Target."""

import csv
import io
import sys
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def main(base):
    with sync_playwright() as playwright:
        chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
        browser = playwright.chromium.launch(executable_path=str(chrome) if chrome.exists() else None)
        page = browser.new_page(accept_downloads=True)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.route("https://fonts.googleapis.com/**", lambda route: route.abort())
        page.route("https://cdn.plot.ly/**", lambda route: route.fulfill(
            content_type="text/javascript", body="window.Plotly={purge(){},newPlot(){return Promise.resolve()},Plots:{resize(){}}}"))
        page.goto(base, wait_until="domcontentloaded")
        page.locator("#cedos-transbo-toggle").check()

        def visit(module):
            page.locator(f'.module-btn[data-module="{module}"]').click()

        visit("tbo")
        page.locator("#file-input").set_input_files({
            "name": "measurements.csv", "mimeType": "text/csv",
            "buffer": b"power,dose,yield\n2,10,7\n4,12,8\n6,10,11\n",
        })
        role = page.locator("#main-table-head th:nth-child(2) .type-toggle")
        role.click()
        role.click()
        page.locator('#tbo-module [data-tab="tbo-priors-tab"]').click()
        target = page.locator('.tbo-prior-num-target[data-col="dose"]')
        target.fill("10")
        target.press("Tab")
        prior = page.evaluate("structuredClone(window.priorConfigs.dose)")
        assert float(prior["target_value"]) == 10

        def upload(module, records):
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
            page.locator(f"#{module}-setup-upload-input").set_input_files({
                "name": "setup.csv", "mimeType": "text/csv", "buffer": output.getvalue().encode(),
            })

        visit("sa")
        with page.expect_download() as event:
            page.locator("#sa-setup-download-btn").click()
        with event.value.path().open(encoding="utf-8-sig", newline="") as source:
            records = list(csv.DictReader(source))
        dose = next(row for row in records if row["name"] == "dose")
        assert dose["record_type"] == "feature" and dose["type"] == "continuous" and dose["target"] == ""
        dose["type"], dose["included"] = "categorical", "false"
        upload("sa", records)
        preview = page.locator("#setup-import-preview")
        apply = page.locator("#setup-import-apply")
        expect(preview).to_contain_text("Dataset role changes: None")
        apply.click()
        expect(page.locator("#sa-setup-csv-status")).to_contain_text("Applied")
        assert page.evaluate("window.saFeatureConfigs.dose") == {"type": "categorical", "included": False}
        assert page.evaluate("window.columnRoles.dose") == "prior"
        assert page.evaluate("window.priorConfigs.dose") == prior

        visit("tbo")
        upload("tbo", records)
        expect(page.locator("#tbo-setup-csv-status")).to_contain_text("Prior Targets")
        visit("doe")
        upload("doe", records)
        expect(apply).to_be_visible()
        page.locator("#setup-import-cancel").click()
        visit("sa")
        dose.update(record_type="objective", type="minimize", importance="40", included="true")
        next(row for row in records if row["name"] == "yield")["importance"] = "60"

        # A failure after assigning the shared role must recover the actual Prior
        # and its SA override, including when the rollback repaints the SA form.
        upload("sa", records)
        expect(preview).to_contain_text("dose: feature → objective")
        expect(preview).to_contain_text("will remove the TransBO Prior Target")
        page.evaluate("""() => {
            const el = document.getElementById('sa-objective-constraints-list');
            el.replaceChildren = () => { delete el.replaceChildren; throw Error('test rollback'); };
        }""")
        apply.click()
        expect(page.locator("#sa-setup-csv-status")).to_contain_text("test rollback")
        assert page.evaluate("window.columnRoles.dose") == "prior"
        assert page.evaluate("window.priorConfigs.dose") == prior
        assert page.evaluate("window.saFeatureConfigs.dose") == {"type": "categorical", "included": False}

        upload("sa", records)
        expect(preview).to_contain_text("will remove the TransBO Prior Target")
        page.locator("#setup-import-cancel").click()
        assert page.evaluate("window.priorConfigs.dose") == prior

        for suspend in (True, False):
            if suspend:
                page.locator("#cedos-transbo-toggle").uncheck()
                assert page.evaluate("window.cedos.hasSuspendedPrior('dose')")
            else:
                # The first import made dose an Objective. Select it as a Prior
                # again and exercise the same explicit change with TransBO on.
                role.click()
                page.locator('#tbo-module [data-tab="tbo-priors-tab"]').click()
                target.fill("12")
                target.press("Tab")
                visit("sa")
            upload("sa", records)
            expect(preview).to_contain_text("will remove the TransBO Prior Target")
            apply.click()
            expect(page.locator("#sa-setup-csv-status")).to_contain_text("Cleared TransBO Prior Targets for dose")
            if suspend:
                page.locator("#cedos-transbo-toggle").check()
            visit("tbo")
            assert page.evaluate("window.columnRoles.dose") == "objective"
            assert page.evaluate("window.priorConfigs.dose === undefined && !window.cedos.hasSuspendedPrior('dose')")
        assert not errors, errors
        browser.close()
        print("SA export, active/suspended Prior setup imports, rollback and role-change previews passed.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5097")
