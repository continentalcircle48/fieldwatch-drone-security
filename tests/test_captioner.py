import unittest
from types import SimpleNamespace

from backend.pipeline.captioner import describe_image, safe_caption


class CaptionTests(unittest.TestCase):
    def test_caption_request_contains_image_and_uses_supplied_model(self):
        class Responses:
            def create(self, **kwargs):
                self.request = kwargs
                return SimpleNamespace(output_text=" A person is visible. ")
        responses = Responses()
        result = describe_image(SimpleNamespace(responses=responses), "vision-model", b"image")
        self.assertEqual(result, "A person is visible.")
        self.assertEqual(responses.request["model"], "vision-model")
        self.assertEqual(responses.request["input"][0]["content"][1]["image_url"], "data:image/jpeg;base64,aW1hZ2U=")

    def test_empty_caption_is_rejected(self):
        client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(output_text=" ")))
        with self.assertRaises(ValueError):
            describe_image(client, "vision-model", b"image")

    def test_service_failures_fall_back_instead_of_crashing(self):
        def unavailable(**kwargs):
            raise ConnectionError("service unavailable")
        self.assertEqual(safe_caption(SimpleNamespace(responses=SimpleNamespace(create=unavailable)), "vision-model", b"image"), (None, "ConnectionError"))
        empty = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(output_text="")))
        self.assertEqual(safe_caption(empty, "vision-model", b"image"), (None, "ValueError"))
        working = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(output_text="A car.")))
        self.assertEqual(safe_caption(working, "vision-model", b"image"), ("A car.", None))


if __name__ == "__main__":
    unittest.main()