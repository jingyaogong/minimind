import unittest

from scripts import eval_toolcall, web_demo
from trainer import train_agent


class DemoToolFixturesTest(unittest.TestCase):
    def test_each_tool_returns_the_requested_sample_in_its_public_shape(self):
        for run in (train_agent.execute_tool, eval_toolcall.execute_tool):
            self.assertEqual(run("get_current_weather", {"location": "西安"}),
                             {"city": "西安", "temperature": "16°C", "condition": "大风", "humidity": "65%"})
            self.assertEqual(run("get_exchange_rate", {"from_currency": "USD", "to_currency": "EUR"}),
                             {"from": "USD", "to": "EUR", "rate": 0.92})
        args = {"text": "Good morning", "target_language": "chinese"}
        self.assertEqual(train_agent.execute_tool("translate_text", args), {"translated_text": "早上好"})
        self.assertEqual(eval_toolcall.execute_tool("translate_text", args), {"translated": "早上好"})
        self.assertEqual(web_demo.execute_tool("get_current_weather", {"city": "西安"}), {"result": "西安: 大风, 16°C"})
        self.assertEqual(web_demo.execute_tool("get_exchange_rate", {"from_currency": "USD", "to_currency": "EUR"}),
                         {"result": "1 USD = 0.92 EUR"})
        self.assertEqual(web_demo.execute_tool("translate_text", {"text": "Good morning", "target_lang": "chinese"}),
                         {"result": "[翻译结果]: 早上好"})
        self.assertEqual(eval_toolcall.execute_tool("get_exchange_rate", {"from_currency": " usd ", "to_currency": "USD"}),
                         {"from": "USD", "to": "USD", "rate": 1.0})

    def test_unavailable_city_pair_or_translation_returns_an_error(self):
        for run in (train_agent.execute_tool, eval_toolcall.execute_tool, web_demo.execute_tool):
            city = "city" if run is web_demo.execute_tool else "location"
            lang = "target_lang" if run is web_demo.execute_tool else "target_language"
            for name, args in (("get_current_weather", {city: "Reykjavik"}),
                               ("get_exchange_rate", {"from_currency": "CHF", "to_currency": "JPY"}),
                               ("translate_text", {"text": "Good night", lang: "chinese"})):
                with self.subTest(surface=run.__module__, tool=name):
                    self.assertIn("error", run(name, args, {name}))
            self.assertIn("error", run("get_current_weather", {city: "西安"}, {"calculate_math"}))

    def test_weather_respects_the_unit_advertised_by_the_cli(self):
        run = eval_toolcall.execute_tool
        self.assertEqual(run("get_current_weather", {"location": "Tokyo", "unit": "fahrenheit"})["temperature"], "53.6°F")
        self.assertEqual(run("get_current_weather", {"location": "Tokyo", "unit": "celsius"})["temperature"], "12°C")
        self.assertEqual(run("get_current_weather", {"location": "tokyo"})["city"], "Tokyo")
        self.assertIn("error", run("get_current_weather", {"location": "Tokyo", "unit": "kelvin"}))


if __name__ == "__main__":
    unittest.main()
