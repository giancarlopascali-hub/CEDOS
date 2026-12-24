"""Test manual CSVs and Auto cycles with real IMEX folders and simulated optimizer jobs."""

import csv
import json
import sys
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imex.cedos_imex import FolderBridge


BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5091").rstrip("/")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def make_page(browser, url=BASE):
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    jobs = {}

    def submit_job(route):
        body = route.request.post_data_json
        features = body["features"]
        suggestion = {}
        for feature in features:
            suggestion[feature["name"]] = (
                feature.get("choices", ["A"])[0]
                if feature.get("type") == "categorical" else 4
            )
        job_id = "smoke-" + str(len(jobs) + 1)
        jobs[job_id] = suggestion
        route.fulfill(status=200, content_type="application/json", body=json.dumps({
            "job_id": job_id, "status": "queued"
        }))

    def job_status(route):
        job_id = route.request.url.rsplit("/", 1)[-1]
        route.fulfill(status=200, content_type="application/json", body=json.dumps({
            "status": "completed", "result": {
                "suggestions": [jobs[job_id]], "constraint_status": {}
            }
        }))

    page.route("**/bo_submit", submit_job)
    page.route("**/transfer_optimize_submit", submit_job)
    page.route("**/job_status/smoke-*", job_status)
    bundle = Path(__file__).resolve().parents[2] / ".local/sa-report-smoke/plotly-2.24.1.min.js"
    if bundle.is_file():
        page.route("https://cdn.plot.ly/**", lambda route: route.fulfill(path=bundle, content_type="text/javascript"))
    response = page.goto(url, wait_until="domcontentloaded", timeout=45000)
    assert response.status == 200
    page.wait_for_function("Boolean(window.cedos && window.initAutoModule)")
    return page, errors


def imex_headers(page):
    link = page.locator('#auto-server-url-display').input_value()
    parts = urlsplit(link)
    key = parse_qs(parts.fragment).get('imex', [''])[0]
    return {'X-CEDOS-Exchange':key} if key else {}


def run_pairing(browser):
    page, errors = make_page(browser)
    page.locator('#cedos-auto-toggle').check()
    page.locator('.module-btn[data-module="auto"]').click()
    link = page.locator('#auto-server-url-display').input_value()
    if page.locator('body').get_attribute('data-hosted-environment') == 'true':
        assert len(imex_headers(page)['X-CEDOS-Exchange']) == 64
        independent, independent_errors = make_page(browser)
        assert imex_headers(independent) != imex_headers(page)
        assert not independent_errors
        independent.close()
    page.context.grant_permissions(['clipboard-read', 'clipboard-write'], origin=BASE)
    page.locator('#auto-copy-url').click()
    assert page.evaluate('navigator.clipboard.readText()') == link
    connected, launch_errors = make_page(browser, link if '#' in link else link + '/#auto')
    assert connected.evaluate('window.currentModule') == 'auto'
    assert connected.locator('#cedos-auto-toggle').is_checked()
    assert connected.locator('#auto-server-url-display').input_value() == link
    connected.reload(wait_until='domcontentloaded')
    connected.wait_for_function("Boolean(document.querySelector('#auto-server-url-display')?.value)")
    assert connected.locator('#auto-server-url-display').input_value() == link
    assert not errors and not launch_errors
    page.close()
    connected.close()
    return 'Copy IMEX URL, launch matching Auto tab and retain exchange across reload'


def configure_existing_data(page, transfer=False):
    page.evaluate("""transfer => {
        window.currentColumns = transfer ? ['x', 'z', 'source', 'y'] : ['x', 'y'];
        window.currentData = transfer
            ? [[1, 2, 'A', 1], [2, 1, 'A', 2], [3, 4, 'A', 3]]
            : [[1, 1], [2, 2], [3, 3]];
        window.columnRoles = transfer
            ? {x:'feature', z:'feature', source:'prior', y:'objective'}
            : {x:'feature', y:'objective'};
        window.boFeatureConfigs = {x: {type:'continuous', range:'0,10', included:true}};
        if (transfer) window.boFeatureConfigs.z = {type:'continuous', range:'0,10', included:true};
        window.saFeatureConfigs = {x: {type:'continuous', included:true}};
        window.objectiveConfigs = {y: {
            name:'y', type:'maximize', target:'', importance:100, included:true
        }};
        if (transfer) window.priorConfigs = {source: {
            col_type:'categorical', target_value:'B', prior_weight:100
        }};
        window.cedos.notifyDatasetMutation('browser smoke fixture');
        window.cedos.switchModuleSafe(transfer ? 'tbo' : 'bo');
        window.renderSetup();
        window.renderMainTable();
    }""", transfer)


def hold_transfer_surface(page):
    # Keep the server worker occupied until the test acknowledges cancellation.
    # This separates the end of the browser request from the end of the fit.
    page.evaluate("""() => {
        const original = window.fetch;
        const job = window.autoSmokeSurface = {submitted: 0, optimizerCalls: 0, overlaps: 0};
        const reply = body => new Response(JSON.stringify(body), {headers: {'Content-Type':'application/json'}});
        window.fetch = (url, options) => {
            if (url === '/transfer_surface_submit') {
                job.submitted++;
                return Promise.resolve(reply({job_id:'auto-surface',status:'queued'}));
            }
            if (url === '/job_cancel/auto-surface') {
                job.cancelling = true;
                return Promise.resolve(reply({status:'cancelling'}));
            }
            if (url === '/job_status/auto-surface') {
                if (job.cancelling && !job.released) {
                    return new Promise(resolve => {
                        job.release = () => {
                            job.released = true;
                            resolve(reply({status:'cancelled'}));
                        };
                    });
                }
                return Promise.resolve(reply({status:job.released ? 'cancelled' : 'running'}));
            }
            if (url === '/transfer_optimize_submit') {
                job.optimizerCalls++;
                if (!job.released) job.overlaps++;
            }
            return original(url, options);
        };
    }""")
    page.locator('#tbo-vis-type-select').select_option('contour')
    page.wait_for_function('window.autoSmokeSurface.submitted === 1')


def start_direct_optimizer(page, pending_surface=False, iterations=1):
    page.locator('.module-btn[data-module="auto"]').click()
    page.locator('#check-imex-started').check()
    page.locator('#auto-select-bo').click()
    optimizer = page.evaluate('window.cedos.activeOptimizer')
    assert page.evaluate('window.currentModule') == optimizer
    assert page.evaluate('document.activeElement.id') == f'{optimizer}-setup-card'
    if pending_surface:
        hold_transfer_surface(page)
    page.locator(f'#{optimizer}-module .back-to-auto-btn').click()
    assert not page.locator('#upload-section').is_visible()
    assert page.locator('#check-bo-ready').is_checked()
    page.locator('#auto-stop-type').select_option('iterations')
    page.locator('#auto-stop-value').fill(str(iterations))
    assert page.locator('#execute-autobo-btn').is_visible()
    page.locator('#execute-autobo-btn').click()
    if pending_surface:
        page.wait_for_function("""() => window.autoSmokeSurface.release &&
            (window.cedos.campaignState === 'optimizing' || window.autoSmokeSurface.overlaps)""")
        assert page.evaluate('window.autoSmokeSurface.optimizerCalls') == 0
        page.evaluate('window.autoSmokeSurface.release()')
    page.wait_for_function("window.cedos.campaignState === 'awaiting_hardware'", timeout=30000)
    if pending_surface:
        assert page.evaluate('window.autoSmokeSurface.optimizerCalls') == 1
        assert page.evaluate('window.autoSmokeSurface.overlaps') == 0


def send_hardware_result(page, measured=42):
    with tempfile.TemporaryDirectory() as folder:
        outgoing, incoming = Path(folder) / 'out', Path(folder) / 'in'
        link = page.locator('#auto-server-url-display').input_value()
        bridge = FolderBridge(link, outgoing, incoming)
        assert bridge.poll_once()
        proposal = bridge.active
        assert proposal and not list(incoming.iterdir())
        path, = outgoing.iterdir()
        with path.open(encoding='utf-8', newline='') as stream:
            exported = list(csv.DictReader(stream))
        assert list(exported[0]) == (['x', 'z'] if 'source' in proposal['columns'] else ['x'])
        assert len(exported) == len(proposal['rows'])
        analyzer = incoming / 'measured.csv'
        if isinstance(measured, str):
            analyzer.write_text(measured, encoding='utf-8')
        else:
            analyzer.write_text('y\n' + f'{measured}\n' * len(exported), encoding='utf-8')
        assert bridge.poll_once()
        assert [p.name for p in incoming.iterdir()] == ['SENT_measured.csv']
        return proposal


def run_manual_csv(browser, module):
    page, errors = make_page(browser)
    dialogs = []

    def accept(dialog):
        dialogs.append(dialog.message)
        dialog.accept()
    page.on('dialog', accept)
    prefix = '' if module == 'bo' else module + '-'
    if module == 'doe':
        page.evaluate("""async () => {
            const {renderDoEResults} = await import('/static/js/modules/doe.js');
            window.currentDoEFeatures = ['z', 'x'].map(name => ({name,type:'continuous',range:'0,10'}));
            window.currentDoEObjectives = [{name:'y'}];
            window.suggestionsData = [{x:1, z:4}, {x:2, z:3}];
            renderDoEResults();
        }""")
        expected = [['z', 'x'], ['4', '1'], ['3', '2']]
        expected_rows = [['4', '1', '7.5'], ['3', '2', '0']]
    elif module == 'tbo':
        page.locator('#cedos-transbo-toggle').check()
        configure_existing_data(page, True)
        page.evaluate("window.renderTBOResults({suggestions:[{x:1,z:4},{x:2,z:3}]})")
        expected = [['x', 'z'], ['1', '4'], ['2', '3']]
        expected_rows = [['1', '4', 'B', '7.5'], ['2', '3', 'B', '0']]
    else:
        configure_existing_data(page)
        page.evaluate("""() => {
            window.currentColumns.push('omitted feature','omitted objective');
            window.currentData.forEach(row => row.push(3, 1));
            window.columnRoles['omitted feature'] = 'feature';
            window.columnRoles['omitted objective'] = 'objective';
            window.boFeatureConfigs['omitted feature'] = {type:'continuous',range:'0,10',included:false};
            window.objectiveConfigs['omitted objective'] = {type:'maximize',importance:0,included:false};
            window.renderSetup();
            window.renderMainTable();
        }""")
        page.evaluate("async () => (await import('/static/js/modules/bo.js')).runBO()")
        expected = [['x'], ['4']]
        expected_rows = [['4', '7.5', '', '']]
    with page.expect_download() as download:
        page.locator('#' + prefix + 'export-features-btn').click()
    with download.value.path().open(newline='', encoding='utf-8-sig') as stream:
        assert list(csv.reader(stream)) == expected
    with page.expect_file_chooser() as picker:
        page.locator('#' + prefix + 'import-results-btn').click()
    picker.value.set_files({'name':'sample.csv', 'mimeType':'text/csv',
                            'buffer': b'y (Result)\n7.5\n' + (b'0\n' if len(expected_rows) == 2 else b'')})
    if module == 'doe':
        page.locator('#doe-commit-suggestions-btn').click()
    count = (0 if module == 'doe' else 3) + len(expected_rows)
    page.wait_for_function('count => window.currentData?.length === count', arg=count, timeout=10000)
    assert page.evaluate('n => window.currentData.slice(-n)', len(expected_rows)) == expected_rows
    assert any('matched by row order' in message for message in dialogs), dialogs
    assert not errors, errors
    page.close()
    return f'{module} manual feature export and ordered objective import'


def run_auto_unlock(browser, transfer=False):
    page, errors = make_page(browser)
    module = 'tbo' if transfer else 'bo'
    prefix = 'tbo-' if transfer else ''
    toggle = page.locator('#cedos-auto-toggle')
    notice = page.locator('#cedos-notice')
    toggle.check()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    configure_existing_data(page, transfer)
    start_direct_optimizer(page)
    page.locator(f'.module-btn[data-module="{module}"]').click()
    run = page.locator(f'#{prefix}run-btn')
    run.click()
    assert notice.is_visible() and 'Manual runs' in notice.inner_text()
    assert toggle.is_disabled()
    page.locator('.module-btn[data-module="auto"]').click()
    page.locator('#execute-autobo-btn').click()
    page.wait_for_function("window.cedos.campaignState === 'cancelled'")
    assert notice.is_hidden() and not notice.text_content()
    toggle.uncheck()
    page.locator(f'.module-btn[data-module="{module}"]').click()
    run.click()
    page.locator(f'#{prefix}results-section').wait_for(state='visible', timeout=15000)
    assert notice.is_hidden() and not errors, errors
    page.close()
    return f'{module} manual run after stopping and hiding Auto'


def saved_log(page):
    page.locator('.module-btn[data-module="auto"]').click()
    entries = page.locator('#auto-activity-log > *').all_text_contents()
    with page.expect_download() as event:
        page.locator('#save-auto-log-btn').click()
    log = event.value
    assert log.suggested_filename.startswith('cedos_auto_') and log.suggested_filename.endswith('.txt')
    saved = log.path().read_text(encoding='utf-8')
    assert entries and all(entry in saved for entry in entries)
    return saved


def run_iteration_log(browser, transfer=False):
    page, errors = make_page(browser)
    page.on('dialog', lambda dialog: dialog.accept())
    page.locator('#cedos-auto-toggle').check()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    configure_existing_data(page, transfer)
    page.evaluate("""transfer => {
        if (transfer) {
            window.currentColumns.push('cost');
            window.currentData.forEach((row, i) => row.push(3 - i));
            window.columnRoles.cost = 'objective';
            window.objectiveConfigs.y.importance = 50;
            window.objectiveConfigs.cost = {name:'cost',type:'minimize',target:'',importance:50,included:true};
        } else {
            Object.assign(window.objectiveConfigs.y, {type:'target',target:'4'});
        }
        window.cedos.notifyDatasetMutation('Dataset uploaded');
        window.renderSetup();
        window.renderMainTable();
    }""", transfer)
    start_direct_optimizer(page, iterations=2)
    send_hardware_result(page, measured='y,cost\n4,0\n' if transfer else 2)
    page.wait_for_function("""window.autoCurrentIteration === 1 &&
        window.cedos.campaignState === 'awaiting_hardware'""", timeout=30000)
    if transfer:
        first = 'Iteration 1 (TransBO) | Global Success | Batch best 150.00% | Best so far 150.00%'
        second = 'Iteration 2 (TransBO) | Global Success | Batch best 0.00% | Best so far 150.00%'
    else:
        first = 'Iteration 1 (BO) | y match to target 4 | Batch best 33.33% | Best so far 66.67%'
        second = 'Iteration 2 (BO) | y match to target 4 | Batch best 100.00% | Best so far 100.00%'
    assert page.locator('#auto-best-score').text_content() == ('150.00%' if transfer else '66.67%')
    midway = page.locator('#auto-activity-log').text_content()
    assert first in midway and 'Iteration 2 (' not in midway, midway
    send_hardware_result(page, measured='y,cost\n1,3\n' if transfer else 4)
    page.wait_for_function("window.cedos.campaignState === 'completed'", timeout=25000)
    saved = saved_log(page)
    assert saved.count(first) == saved.count(second) == 1, saved
    assert saved.index(first) < saved.index(second) < saved.index('Stopping condition met')
    assert not errors, errors
    page.close()
    return ('TransBO Global Success' if transfer else 'BO target match') + ' per iteration and exported log'


def run_direct(browser, transfer=False):
    page, errors = make_page(browser)
    auto_guide = page.locator('a[href="/auto-guide"]').first
    back_to_auto = page.locator('#doe-module .back-to-auto-btn')
    assert not auto_guide.is_visible()
    assert not back_to_auto.is_visible()
    page.locator('#cedos-auto-toggle').check()
    assert auto_guide.is_visible()
    assert back_to_auto.is_visible()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    assert page.evaluate('window.cedos.activeOptimizer') == ('tbo' if transfer else 'bo')
    assert page.locator('.module-btn[data-module="bo"]').is_visible() != transfer
    assert page.locator('.module-btn[data-module="tbo"]').is_visible() == transfer
    optimizer = 'tbo' if transfer else 'bo'
    visible = page.locator('.module-switcher .module-btn:visible')
    assert visible.evaluate_all('(buttons) => buttons.map(b => b.dataset.module)') == ['auto', 'doe', optimizer, 'sa']
    auto = visible.first
    color = auto.evaluate('(b) => getComputedStyle(b).backgroundColor')
    assert color != visible.nth(3).evaluate('(b) => getComputedStyle(b).backgroundColor')
    auto.click()
    page.wait_for_function('(color) => getComputedStyle(document.querySelector(\'.module-btn[data-module="auto"]\')).backgroundColor !== color', arg=color)
    assert not page.locator('#upload-section').is_visible()
    page.locator('#check-imex-started').check()
    page.locator('#auto-select-bo').click()
    assert page.evaluate('window.currentModule') == optimizer
    assert page.evaluate('document.activeElement.id') == 'upload-section'
    page.locator('#file-input').set_input_files({
        'name': 'measured.csv', 'mimeType': 'text/csv', 'buffer': b'x,y\n1,3\n2,4\n3,5\n'
    })
    page.wait_for_function('window.currentData?.length === 3')
    page.locator(f'#{optimizer}-module .back-to-auto-btn').click()
    assert page.locator('#check-bo-ready').is_checked()
    assert page.locator('#data-section').is_visible()
    assert not page.locator('#upload-section').is_visible()
    page.evaluate('window.performFullAppReset()')
    assert not page.locator('#upload-section').is_visible()
    assert not page.locator('#data-section').is_visible()
    for module in ['doe', 'bo', 'tbo', 'sa']:
        assert page.locator(f'#{module}-setup-download-btn').count() == 1
        assert page.locator(f'#{module}-setup-upload-btn').count() == 1
    configure_existing_data(page, transfer)
    start_direct_optimizer(page, pending_surface=transfer)
    proposal = send_hardware_result(page)
    assert proposal['optimizer'] == ('tbo' if transfer else 'bo')
    if transfer:
        assert proposal['rows'][0]['source'] == 'B'
        assert page.evaluate('window.columnRoles.source') == 'prior'
    page.wait_for_function("window.cedos.campaignState === 'completed'", timeout=20000)
    snapshot = page.evaluate('({data:window.currentData, iterations:window.autoCurrentIteration})')
    assert snapshot['iterations'] == 1
    assert snapshot['data'][-1][-1] == 42
    saved = saved_log(page)
    assert 'Measured batches: 1' in saved and 'State: completed' in saved
    label = 'TransBO' if transfer else 'BO'
    assert f'{label} baseline | y (maximize, reference %) | Best so far 3.000 (100.00%)' in saved
    assert f'Iteration 1 ({label}) | y (maximize, reference %) | Batch best 42.000 (2050.00%) | Best so far 42.000 (2050.00%)' in saved
    assert not errors, errors
    page.close()
    return 'direct TransBO' if transfer else 'direct BO'


def run_doe_handoff(browser):
    page, errors = make_page(browser)
    page.on('dialog', lambda dialog: dialog.accept())
    page.locator('#cedos-auto-toggle').check()
    page.locator('#cedos-transbo-toggle').check()
    page.route('**/doe', lambda route: route.fulfill(
        status=200, content_type='application/json',
        body=json.dumps({'suggestions': [{'x': 1}], 'metrics': {}})
    ))
    page.locator('#doe-add-feature-btn').click()
    page.locator('#doe-features-list .doe-f-name').fill('x')
    page.locator('#doe-features-list .doe-f-range').fill('0,10')
    page.locator('#doe-objectives-tab').evaluate('(el) => el.classList.remove("hidden")')
    page.locator('#doe-add-objective-btn').click()
    page.locator('#doe-objectives-list .doe-o-name').fill('y')
    page.locator('.module-btn[data-module="auto"]').click()
    page.locator('#check-imex-started').check()
    page.locator('#auto-select-doe').click()
    assert page.evaluate('window.currentModule') == 'doe'
    assert not page.locator('#upload-section').is_visible()
    page.locator('#doe-module .back-to-auto-btn').click()
    page.locator('#execute-autodoe-btn').click()
    page.wait_for_function("window.cedos.campaignState === 'awaiting_hardware'", timeout=20000)
    proposal = send_hardware_result(page, measured=12)
    assert proposal['optimizer'] == 'doe'
    page.wait_for_function("window.cedos.campaignState === 'review_optimizer'", timeout=20000)
    assert page.evaluate('window.currentModule') == 'tbo'
    assert page.evaluate('window.currentData[0][1]') == 12
    assert page.evaluate('window.cedos.canImportSetup("tbo")')
    page.locator('#tbo-module .back-to-auto-btn').click()
    page.locator('#auto-stop-type').select_option('iterations')
    page.locator('#auto-stop-value').fill('1')
    page.locator('#execute-autobo-btn').click()
    page.wait_for_function("window.cedos.campaignState === 'awaiting_hardware'", timeout=30000)
    optimized = send_hardware_result(page, measured=99)
    assert optimized['optimizer'] == 'tbo'
    page.wait_for_function("window.cedos.campaignState === 'completed'", timeout=20000)
    assert page.evaluate('window.autoCurrentIteration') == 1
    assert page.evaluate('window.currentData[1][1]') == 99
    saved = saved_log(page)
    assert 'DoE baseline |' in saved and 'Iteration 1 (TransBO)' in saved and 'Iteration 2 (' not in saved
    assert not errors, errors
    page.close()
    return 'DoE to TransBO review and measured optimization'


def run_reload_recovery(browser):
    page, errors = make_page(browser)
    page.on('dialog', lambda dialog: dialog.accept())
    page.locator('#cedos-auto-toggle').check()
    configure_existing_data(page)
    start_direct_optimizer(page)
    old_id = page.evaluate('sessionStorage.getItem("cedosAutoCampaignId")')
    assert old_id
    page.reload(wait_until='domcontentloaded')
    page.locator('#cedos-auto-toggle').check()
    page.locator('.module-btn[data-module="auto"]').click()
    page.locator('#auto-recover-btn').wait_for(timeout=15000)
    page.locator('#auto-recover-btn').click()
    page.wait_for_function('!document.getElementById("auto-recover-btn")')
    status = page.request.get(BASE + '/auto/status', params={'campaign_id': old_id}, headers=imex_headers(page)).json()
    assert status['status'] == 'cancelled'
    assert not errors, errors
    page.close()
    return 'reload recovery releases orphaned proposal'


def run_blank_objective(browser, transfer=False):
    page, errors = make_page(browser)
    page.on('dialog', lambda dialog: dialog.accept())
    page.locator('#cedos-auto-toggle').check()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    configure_existing_data(page, transfer)
    start_direct_optimizer(page)
    csv_body = 'y\n""\n'
    send_hardware_result(page, measured=csv_body)
    page.wait_for_function("window.cedos.campaignState === 'completed'", timeout=20000)
    row = page.evaluate('window.currentData[window.currentData.length - 1]')
    assert row[-1] == '', row
    assert page.evaluate('window.autoNoImprovementCount') == 0
    assert 'blank measurements' in page.locator('#auto-activity-log').text_content()
    if transfer:
        assert row[2] == 'B', row
    assert not errors, errors
    page.close()
    return f"{'TransBO' if transfer else 'BO'} accepts blank objective cell and completes"


def run_retry_after_blank(browser, transfer=False):
    """An offline acknowledgement must not lose the row or launch another proposal early."""
    page, errors = make_page(browser)
    page.on('dialog', lambda dialog: dialog.accept())
    page.locator('#cedos-auto-toggle').check()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    configure_existing_data(page, transfer)
    training = []
    attempts = []

    def watch_submit(req):
        if req.url.endswith(('/bo_submit', '/transfer_optimize_submit')):
            training.append(req.post_data_json['data'])

    def acknowledge(route):
        attempts.append(len(training))
        if len(attempts) <= 3:
            route.fulfill(status=503, json={'error': 'simulated temporary outage'})
        else:
            route.continue_()

    page.on('request', watch_submit)
    page.route('**/auto/results/*/ack', acknowledge)
    start_direct_optimizer(page, iterations=2)
    send_hardware_result(page, measured='y\n""\n')
    page.wait_for_function("""window.autoCurrentIteration === 1 &&
        window.cedos.campaignState === 'awaiting_hardware'""", timeout=35000)
    assert attempts == [1, 1, 1, 1] and len(training) == 2, (attempts, len(training))
    assert len(training[1]) == 4 and training[1][-1][-1] == ''
    send_hardware_result(page, measured=0)
    page.wait_for_function("window.cedos.campaignState === 'completed'", timeout=25000)
    assert page.evaluate('window.currentData.slice(-2).map(row => row.at(-1))') == ['', 0]
    assert page.evaluate("window.autoCurrentIteration") == 2
    saved = saved_log(page)
    assert saved.count('Iteration 1 (') == saved.count('Iteration 2 (') == 1
    assert 'Batch best unavailable | Best so far 3.000 (100.00%)' in saved
    assert 'Batch best 0.000 (-50.00%) | Best so far 3.000 (100.00%)' in saved
    assert not errors, errors
    page.close()
    return f"{'TransBO' if transfer else 'BO'} blank batch retained, confirmation retried, second batch measured"


def run_row_mismatch(browser, transfer=False):
    page, errors = make_page(browser)
    dialogs = []
    def accept(dialog):
        dialogs.append(dialog.message)
        dialog.accept()
    page.on('dialog', accept)
    page.locator('#cedos-auto-toggle').check()
    page.locator('#cedos-transbo-toggle').set_checked(transfer)
    configure_existing_data(page, transfer)
    start_direct_optimizer(page)
    before_len = page.evaluate('window.currentData.length')
    send_hardware_result(page, measured='y\n10\n20\n')
    page.wait_for_function("window.cedos.campaignState === 'cancelled'", timeout=20000)
    assert any('Mismatch: Received 2 objective results from IMEX, but expected 1' in msg for msg in dialogs), dialogs
    after_len = page.evaluate('window.currentData.length')
    assert after_len == before_len - 1, (before_len, after_len)
    assert 'Iteration 1 (' not in page.locator('#auto-activity-log').text_content()
    assert not errors, errors
    page.close()
    return f"{'TransBO' if transfer else 'BO'} alerts, stops and drops empty pending rows on mismatch"


if __name__ == '__main__':
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, executable_path=CHROME)
        try:
            for module in ('doe', 'bo', 'tbo'):
                print('PASS:', run_manual_csv(browser, module))
            for transfer in (False, True):
                print('PASS:', run_auto_unlock(browser, transfer))
            for transfer in (False, True):
                print('PASS:', run_iteration_log(browser, transfer))
                print('PASS:', run_blank_objective(browser, transfer))
                print('PASS:', run_row_mismatch(browser, transfer))
                print('PASS:', run_retry_after_blank(browser, transfer))
            for result in [run_pairing(browser), run_direct(browser), run_direct(browser, True),
                           run_doe_handoff(browser), run_reload_recovery(browser)]:
                print('PASS:', result)
        finally:
            browser.close()
