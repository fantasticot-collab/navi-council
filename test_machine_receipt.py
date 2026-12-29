import hashlib
import hmac
import json
import secrets
import unittest
from unittest.mock import AsyncMock

import machine_receiver as receiver


class ReceiptTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.event = dict(stage="stable", model="gemini-3.5-flash-lite", ok=True,
                          outcome="http_ok", http_status=200)
        self.result = dict(status="OK", text="30 minutes", actualApiCalls=1,
                           apiEvents=[self.event])

    def test_receipt(self):
        self.assertTrue(receiver.valid_receipt(self.result))
        for change in (dict(stage="other"), dict(model="other"), dict(ok=1),
                       dict(http_status=200.0), dict(outcome="error"), dict(extra=True)):
            with self.subTest(change=change):
                self.assertFalse(receiver.valid_receipt(dict(self.result, apiEvents=[self.event | change])))

    def test_invalid_result(self):
        for change in (dict(actualApiCalls=True), dict(actualApiCalls=2),
                       dict(apiEvents=[self.event]*2), dict(apiEvents=[None]),
                       dict(text=chr(0xD800))):
            self.assertFalse(receiver.valid_receipt(self.result | change))

    async def test_grant_before_consume_and_event_after_review(self):
        now = 1798473600000
        key = secrets.token_hex(32)
        consume = AsyncMock(return_value=True)
        review = AsyncMock(return_value=self.result)
        for name, code in (("other", 403), ("B-LAB-COUNCIL-01", 200), ("B-LAB-COUNCIL-01", 502)):
            if code == 502:
                self.event["http_status"] = 500
            raw = json.dumps(dict(version=1, grantId=name, slot=now//1800000, fence="test",
                                  expiresAt=now+60000, questionSha=receiver.QUESTION_SHA)).encode()
            sig = hmac.new(key.encode(), receiver.DOMAIN + raw, hashlib.sha256).hexdigest()
            status, _ = await receiver.handle(body=raw, signature=sig, secret=key, enabled=True,
                                              authority=consume, review=review, clock=lambda: now)
            self.assertEqual(status, code)
            if code == 403:
                consume.assert_not_awaited()
                review.assert_not_awaited()
