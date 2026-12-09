import pytest
import numpy as np
from tools.augment_naf_her_research_questions import metrics

def test_stability_distinguishes_criterion_collapse_and_tail_variation():
    values=[0,.95,.90,.4,.8,.7,.7]
    result=metrics([dict(step=i*2000,success_rate=v) for i,v in enumerate(values)])
    assert result['criterion_reached'] and result['capped_interactions']==4000
    assert result['max_drawdown_pp']==pytest.approx(55)
    assert result['final_drop_pp']==pytest.approx(25)
    assert result['tail_sd_pp']==pytest.approx(100*np.std(values[-5:]))
    assert result['collapse_after_criterion'] is True

def test_budget_cap_is_not_a_successful_crossing():
    result=metrics([dict(step=i*2000,success_rate=.85) for i in range(11)])
    assert not result['criterion_reached'] and result['capped_interactions']==20000
    assert result['collapse_after_criterion'] is None
    assert result['max_drawdown_pp']==0 and result['tail_sd_pp']==pytest.approx(0)
