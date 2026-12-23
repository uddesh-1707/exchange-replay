"""The queue enables only actions available to the current local role."""

from html.parser import HTMLParser
from pathlib import Path

from fastapi.testclient import TestClient

from exchange_replay.api import create_app
from exchange_replay.fixtures.case0 import CASE0_ID


class FormButtons(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.action = None
        self.enabled = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form":
            self.action = attrs.get("action")
        elif tag == "button" and self.action:
            self.enabled[self.action] = "disabled" not in attrs

    def handle_endtag(self, tag):
        if tag == "form":
            self.action = None


def test_queue_actions_follow_role_and_phase(tmp_path: Path) -> None:
    """SCR-45: queue actions reflect the current role and proposal phase."""
    app = create_app(db_path=tmp_path / "ex.db", checkpoint_db_path=tmp_path / "ckpt.db")
    client = TestClient(app, follow_redirects=False)
    origin = {"Origin": "http://testserver"}
    base = f"/ui/cases/{CASE0_ID}"

    def buttons():
        parser = FormButtons()
        parser.feed(client.get("/").text)
        return parser.enabled

    assert not buttons()[base + "/start"]
    assert client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin).status_code == 303
    assert buttons()[base + "/start"]
    assert client.post(base + "/start", headers=origin).status_code == 303
    assert not buttons()[base + "/customer-confirm"]
    assert not buttons()[base + "/supervisor-approve"]
    proposal = app.state.store.get_case_bundle(CASE0_ID)["proposals"][0]
    terms = {"proposal_id": proposal["proposal_id"], "proposal_version": proposal["version"], "terms_hash": proposal["terms_hash"]}
    assert client.post("/ui/session", data={"cap_token": "cap_customer_local"}, headers=origin).status_code == 303
    assert buttons()[base + "/customer-confirm"]
    assert not buttons()[base + "/supervisor-approve"]
    assert client.post(base + "/customer-confirm", data=terms, headers=origin).status_code == 303
    assert not buttons()[base + "/customer-confirm"]
    assert client.post("/ui/session", data={"cap_token": "cap_supervisor_local"}, headers=origin).status_code == 303
    assert buttons()[base + "/supervisor-approve"]
    assert not buttons()[base + "/commit"]
    assert client.post(base + "/supervisor-approve", data=terms, headers=origin).status_code == 303
    assert buttons()[base + "/commit"]
    assert client.post("/ui/session", data={"cap_token": "cap_customer_local"}, headers=origin).status_code == 303
    assert not buttons()[base + "/commit"]
    assert not buttons()["/ui/demo/stock-fault"]
    app.state.runner.close()
