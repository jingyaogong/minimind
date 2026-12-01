"""Deterministic sample data shared by the Agent RL trainer and tool demos."""

WEATHER_DATA = {
    "北京": ("28°C", "晴"), "上海": ("15°C", "多云"), "广州": ("32°C", "闷热"),
    "深圳": ("30°C", "晴"), "杭州": ("22°C", "阴"), "成都": ("18°C", "小雨"),
    "武汉": ("25°C", "多云"), "南京": ("20°C", "晴"), "西安": ("16°C", "大风"),
    "重庆": ("26°C", "阴"), "Tokyo": ("12°C", "晴"), "New York": ("8°C", "多云"),
    "London": ("5°C", "小雨"), "Paris": ("10°C", "阴"), "Sydney": ("25°C", "晴朗"),
}
EXCHANGE_DATA = {
    ("USD", "CNY"): 7.21, ("EUR", "CNY"): 7.85, ("GBP", "CNY"): 9.12, ("JPY", "CNY"): 0.048,
    ("USD", "EUR"): 0.92, ("USD", "GBP"): 0.79, ("CNY", "JPY"): 20.83, ("AUD", "CNY"): 4.72,
}
TRANSLATE_DATA = {
    ("你好世界", "english"): "Hello World", ("Good morning", "chinese"): "早上好",
    ("今天天气真好", "english"): "The weather is nice today", ("I love programming", "chinese"): "我喜欢编程",
    ("机器学习很有趣", "english"): "Machine learning is interesting", ("Happy birthday", "chinese"): "生日快乐",
}
_CITY_NAMES = {city.casefold(): city for city in WEATHER_DATA}


def _name(value):
    if not isinstance(value, str):
        raise ValueError("模拟工具参数必须是字符串")
    return value.strip()


def sample_weather(location):
    city = _CITY_NAMES.get(_name(location).casefold())
    if city is None:
        raise ValueError(f"没有这个城市的模拟天气: {location}")
    temperature, condition = WEATHER_DATA[city]
    return {"city": city, "temperature": temperature, "humidity": "65%", "condition": condition}


def sample_exchange(source, target):
    source, target = _name(source).upper(), _name(target).upper()
    if source == target and any(source in pair for pair in EXCHANGE_DATA):
        rate = 1.0
    else:
        try:
            rate = EXCHANGE_DATA[source, target]
        except KeyError:
            raise ValueError(f"没有这个货币对的模拟汇率: {source}/{target}") from None
    return {"from": source, "to": target, "rate": rate}


def sample_translation(text, language):
    if not isinstance(text, str):
        raise ValueError("待翻译文本必须是字符串")
    try:
        return TRANSLATE_DATA[text, _name(language).casefold()]
    except KeyError:
        raise ValueError("没有这段文本和目标语言的模拟译文") from None
