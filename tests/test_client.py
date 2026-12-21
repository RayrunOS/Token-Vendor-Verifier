import unittest

from glm53_verifier.client import derive_urls


class DeriveUrlsTests(unittest.TestCase):
    def test_bigmodel_base(self):
        chat, responses, anthropic = derive_urls("https://open.bigmodel.cn/api/paas/v4")
        self.assertEqual(chat, "https://open.bigmodel.cn/api/paas/v4/chat/completions")
        self.assertEqual(responses, "https://open.bigmodel.cn/api/v1/responses")
        self.assertEqual(anthropic, "https://open.bigmodel.cn/api/anthropic/v1/messages")

    def test_zai_base(self):
        chat, responses, anthropic = derive_urls("https://api.z.ai/api/paas/v4/")
        self.assertEqual(chat, "https://api.z.ai/api/paas/v4/chat/completions")
        self.assertEqual(responses, "https://api.z.ai/api/v1/responses")
        self.assertEqual(anthropic, "https://api.z.ai/api/anthropic/v1/messages")

    def test_generic_v1_relay(self):
        chat, responses, anthropic = derive_urls("https://relay.example.com/v1")
        self.assertEqual(chat, "https://relay.example.com/v1/chat/completions")
        self.assertEqual(responses, "https://relay.example.com/v1/responses")
        self.assertEqual(anthropic, "https://relay.example.com/v1/messages")

    def test_full_chat_url(self):
        chat, _, _ = derive_urls("https://relay.example.com/v1/chat/completions")
        self.assertEqual(chat, "https://relay.example.com/v1/chat/completions")

    def test_root_relay(self):
        chat, responses, anthropic = derive_urls("http://127.0.0.1:9999")
        self.assertEqual(chat, "http://127.0.0.1:9999/chat/completions")
        self.assertEqual(responses, "http://127.0.0.1:9999/responses")
        self.assertEqual(anthropic, "http://127.0.0.1:9999/v1/messages")


if __name__ == "__main__":
    unittest.main()
