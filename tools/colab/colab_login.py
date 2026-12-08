"""Two-step, copy-paste OAuth login for google-colab-cli, one credential file per account.

Why: the CLI keeps its token in ONE fixed OS-keyring slot, so it cannot hold two
accounts. Here each account gets its own authorized_user JSON, used via
`colab --auth adc` + GOOGLE_APPLICATION_CREDENTIALS (see colabx.ps1).

Usage (run with the colab tool's own python):
    python colab_login.py url    a        -> prints the Google sign-in URL
    python colab_login.py finish a CODE   -> exchanges the code, writes a.json
"""
import json
import os
import sys
from importlib import resources

from google_auth_oauthlib.flow import InstalledAppFlow
from colab_cli.auth import PUBLIC_SCOPES, REMOTE_REDIRECT_URI

ACC_DIR = os.path.expanduser("~/.config/colab-accounts")


def client_config() -> dict:
    p = os.path.expanduser("~/.colab-cli-oauth-config.json")
    if os.path.exists(p):
        return json.load(open(p))
    return json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())


def make_flow(state=None, verifier=None) -> InstalledAppFlow:
    flow = InstalledAppFlow.from_client_config(
        client_config(), PUBLIC_SCOPES, state=state, code_verifier=verifier,
        autogenerate_code_verifier=verifier is None,
    )
    flow.redirect_uri = REMOTE_REDIRECT_URI
    return flow


def main() -> None:
    step, acct = sys.argv[1], sys.argv[2]
    os.makedirs(ACC_DIR, exist_ok=True)
    pending = os.path.join(ACC_DIR, f"pending_{acct}.json")
    if step == "url":
        flow = make_flow()
        url, state = flow.authorization_url(prompt="consent", token_usage="remote")
        json.dump({"state": state, "verifier": flow.code_verifier}, open(pending, "w"))
        print(url)
    elif step == "finish":
        p = json.load(open(pending))
        flow = make_flow(p["state"], p["verifier"])
        flow.oauth2session.scope = None
        token = flow.fetch_token(code=sys.argv[3].strip())
        flow.oauth2session.scope = token.get("scope")
        out = os.path.join(ACC_DIR, f"{acct}.json")
        with open(out, "w") as f:
            f.write(flow.credentials.to_json())
        # ADC needs the authorized_user type marker
        d = json.load(open(out))
        d["type"] = "authorized_user"
        json.dump(d, open(out, "w"))
        os.remove(pending)
        print(f"saved {out}")
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
