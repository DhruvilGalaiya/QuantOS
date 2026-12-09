from quantos_platform.analytics.news_calendar import _collapse


def _e(title, time="00:30", source="Forex Factory", country="US", date="2026-12-10", impact="High"):
    return {"date": date, "time": time, "title": title, "country": country, "impact": impact, "why": "w",
            "kind": "Global macro", "source": source}


def test_one_release_is_listed_once():
    items = [_e("Federal Funds Rate"), _e("FOMC Statement"), _e("FOMC Press Conference", "01:00"),
             _e("US Fed rate decision (FOMC)", source="Federal Reserve schedule"),
             _e("Core CPI m/m", "19:00"), _e("CPI y/y", "19:00"), _e("GDP m/m", "12:30", country="UK")]
    out = {(i["title"], i["time"]) for i in _collapse(items)}
    assert out == {("US Fed rate decision (FOMC)", "00:30"), ("US CPI inflation", "19:00"), ("GDP m/m", "12:30")}


def test_different_days_and_countries_stay_separate():
    items = [_e("CPI y/y"), _e("CPI y/y", date="2026-12-11"), _e("CPI y/y", country="China")]
    assert len(_collapse(items)) == 3
