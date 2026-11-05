import numpy as np
import pandas as pd
import pytest
from scripts.audit_transport_robustness import windows, summarize_blocks

def test_windows_use_every_cycle_once_without_overlap():
    w=windows(20,5)
    np.testing.assert_array_equal(w.sum(axis=0),1)
    np.testing.assert_array_equal(w.sum(axis=1),5)
    np.testing.assert_array_equal(w[2],np.r_[np.zeros(10),np.ones(5),np.zeros(5)])
    with pytest.raises(ValueError): windows(20,6)

def test_unpaired_window_contrasts_and_missing_window():
    rows=[]
    for case,values in [('PitchLF',[1.,4.]),('SurgeLF',[2.,3.])]:
        for value in values:
            rows.append(dict(station_D=3.5,region='core',mask='five_case',quantity='coherent_uv',window_cycles=5,case=case,estimate=value))
    df=pd.DataFrame(rows)
    result=summarize_blocks(df).iloc[0]
    assert result.minimum_difference==-2 and result.maximum_difference==2
    assert result.complete_windows and not result.all_window_pairs_same_direction
    df.loc[0,'estimate']=np.nan
    result=summarize_blocks(df).iloc[0]
    assert not result.complete_windows
    assert np.isnan(result.minimum_difference)
    assert not result.all_window_pairs_same_direction
