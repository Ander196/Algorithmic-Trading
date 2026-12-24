from datetime import date

from data.sp500_universe import (
    get_sp500_membership_periods,
    is_sp500_member,
)


def test_csc_retains_historical_membership_until_2015():
    periods = get_sp500_membership_periods("CSC")

    assert any(
        period.start_date == date(2000, 1, 1)
        and period.end_date_exclusive == date(2015, 12, 1)
        for period in periods
    )
    assert is_sp500_member("CSC", "2015-11-30")
    assert not is_sp500_member("CSC", "2015-12-01")


def test_dxc_membership_starts_with_dxc_security_in_2017():
    periods = get_sp500_membership_periods("DXC")

    assert periods
    assert all(period.start_date >= date(2017, 4, 4) for period in periods)
    assert not is_sp500_member("DXC", "2017-04-03")
    assert is_sp500_member("DXC", "2017-04-04")
