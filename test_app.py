import unittest

from app import app, reply


class TourismChatbotTests(unittest.TestCase):
    def test_named_destination_and_season(self):
        response = reply("What is the best time to visit Hunza?")
        self.assertIn("Hunza Valley", response["places"])
        self.assertIn("April to October", response["text"])

    def test_kaghan_alias(self):
        self.assertIn("Naran and Kaghan", reply("Tell me about Kaghan")["places"])

    def test_destination_search(self):
        self.assertIn("Gwadar", reply("beaches coast ocean")["places"])

    def test_no_match(self):
        self.assertIn("could not match", reply("zzzzzzzz")["text"])

    def test_json_endpoint(self):
        with app.test_client() as client:
            self.assertEqual(client.post("/api/chat", json={"message": "hello"}).status_code, 200)
            for payload in ([1], {"message": None}, {"message": 123}, {"message": "x" * 1001}):
                self.assertEqual(client.post("/api/chat", json=payload).status_code, 400)


if __name__ == "__main__":
    unittest.main()
