import numpy as np
import pytest

from nextdoor.inventory import DemandDistribution, campaign_interval


def fixed_plan(*units):
    return tuple(DemandDistribution([day], [1]) for day in units)


def test_campaign_scores_use_maximum_daily_excess_and_finite_sample_rank():
    laws = fixed_plan(5, 12)
    # Pathwise scores are 0, 3, 5 and 8. The (n + 1) rank at alpha=.4 is 3.
    paths = [[5, 12], [8, 11], [0, 16], [3, 20]]
    lower, upper = campaign_interval(laws, paths, alpha=0.4)
    np.testing.assert_array_equal(lower, [0, 7])
    np.testing.assert_array_equal(upper, [10, 17])


def test_campaign_band_starts_with_the_two_forecast_quantiles():
    laws = (DemandDistribution([2, 5, 10, 20], [0.2, 0.3, 0.35, 0.15]),)
    # At alpha=.5, the raw interval is [5, 10]. Interior scores cannot shrink it.
    lower, upper = campaign_interval(laws, [[6], [7], [8], [9]], alpha=0.5)
    np.testing.assert_array_equal(lower, [5])
    np.testing.assert_array_equal(upper, [10])


def test_historical_plans_supply_their_own_forecast_quantiles():
    target = fixed_plan(5, 12)
    historical = (fixed_plan(20, 40), fixed_plan(1, 3), fixed_plan(30, 50))
    paths = [[20, 40], [1, 4], [28, 49]]
    lower, upper = campaign_interval(target, paths, alpha=0.5, calibration_laws=historical)
    np.testing.assert_array_equal(lower, [4, 11])
    np.testing.assert_array_equal(upper, [6, 13])


def test_too_few_calibration_campaigns_return_unbounded_upper_limits():
    lower, upper = campaign_interval(fixed_plan(5, 8), [[5, 8], [7, 8]], alpha=0.1)
    np.testing.assert_array_equal(lower, [0, 0])
    np.testing.assert_array_equal(upper, [np.inf, np.inf])


@pytest.mark.parametrize("alpha", [0, 1, -0.1, np.nan, np.inf])
def test_invalid_campaign_interval_alpha_is_rejected(alpha):
    with pytest.raises(ValueError):
        campaign_interval(fixed_plan(1, 2), [[1, 2]], alpha=alpha)


@pytest.mark.parametrize("paths", [[], [1, 2], [[1]], [[1, -2]], [[1, 2.1]], [[np.nan, 2]]])
def test_invalid_calibration_paths_are_rejected(paths):
    with pytest.raises(ValueError):
        campaign_interval(fixed_plan(1, 2), paths)


def test_calibration_forecasts_align_with_path_rows_and_days():
    plan = fixed_plan(1, 2)
    paths = [[1, 2], [3, 4]]
    with pytest.raises(ValueError):
        campaign_interval(plan, paths, calibration_laws=(plan,))
    with pytest.raises(ValueError):
        campaign_interval(plan, paths, calibration_laws=(plan, fixed_plan(3)))


def test_single_forecast_intervals_use_independent_calibration_labels():
    from nextdoor import NextDoorForecaster

    features = np.arange(50.0).reshape(-1, 1)
    demand = features[:, 0] + 1
    model = NextDoorForecaster(k_neighbours=3, target_transform=None, random_state=42)
    model.train_nn(features[:30], demand[:30])
    model.cv_neighbours(features[30:40], demand[30:40])
    calibration = features[40:49]
    model.calibrate(calibration, model.predict(calibration) + np.arange(1, 10))
    point = model.predict(features[49:])
    lower, upper = model.predict_interval(features[49:], alpha=0.1, method="absolute")
    np.testing.assert_allclose(lower, point - 9)
    np.testing.assert_allclose(upper, point + 9)
    model.train_nn(features[:30], demand[:30])
    with pytest.raises(RuntimeError, match="calibration"):
        model.predict_interval(features[49:])
