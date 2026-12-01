import httpx
import pytest

from bookcam_auth_cli.device_login import DeviceCode, LoginError, poll_for_token

CODE = DeviceCode(
    "dc", "BCDF-GHJK", "https://s/device", "https://s/device?c", expires_in=100, interval=5
)


def _handler(queue):
    def handle(request: httpx.Request) -> httpx.Response:
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    return handle


class Clock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def __call__(self):
        return self.now


def test_pending_then_slow_down_then_token_backs_off_by_five_seconds():
    clock = Clock()
    http = httpx.Client(
        transport=httpx.MockTransport(
            _handler(
                [
                    (400, {"error": "authorization_pending"}),
                    (400, {"error": "slow_down"}),
                    (400, {"error": "authorization_pending"}),
                    (200, {"access_token": "bcam_x"}),
                ]
            )
        )
    )
    assert poll_for_token(http, "https://s", CODE, clock.sleep, clock) == "bcam_x"
    assert clock.sleeps == [5, 5, 10, 10]


@pytest.mark.parametrize(
    "error,fragment", [("access_denied", "denied"), ("expired_token", "expired")]
)
def test_terminal_errors_raise(error, fragment):
    clock = Clock()
    http = httpx.Client(transport=httpx.MockTransport(_handler([(400, {"error": error})])))
    with pytest.raises(LoginError, match=fragment):
        poll_for_token(http, "https://s", CODE, clock.sleep, clock)


def test_gives_up_at_the_deadline():
    clock = Clock()
    http = httpx.Client(
        transport=httpx.MockTransport(
            lambda r: httpx.Response(400, json={"error": "authorization_pending"})
        )
    )
    with pytest.raises(LoginError, match="timed out"):
        poll_for_token(http, "https://s", CODE, clock.sleep, clock)
    assert clock.now >= CODE.expires_in
