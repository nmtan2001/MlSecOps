"""Check that the thin dashboard preserves interactive report scripts."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from happiness_ml import event_store, monitoring
from happiness_ml.monitoring import DriftDatasets


def test_dashboard_embeds_interactive_report(monkeypatch: pytest.MonkeyPatch) -> None:
    report = '<html><body><div id="report"></div><script>document.title="drift";</script></body></html>'
    frames = DriftDatasets(pd.DataFrame({"value": [1]}), pd.DataFrame({"value": range(5)}), "7")
    monkeypatch.setattr(event_store, "load_events", lambda _path: [])
    monkeypatch.setattr(monitoring, "load_champion_model", lambda *_args: ("7", object()))
    monkeypatch.setattr(monitoring, "prepare_drift_datasets", lambda *_args: frames)
    monkeypatch.setattr(monitoring, "create_drift_report_html", lambda *_args: report)
    dashboard = Path(__file__).resolve().parents[1] / "apps/drift_dashboard.py"

    app = AppTest.from_file(str(dashboard)).run(timeout=120)

    assert not app.exception
    assert not app.error
    assert [metric.value for metric in app.metric] == ["7", "5"]
    iframes = app.get("iframe")
    assert len(iframes) == 1
    assert iframes[0].proto.srcdoc == report
