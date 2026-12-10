import pytest


from ml_model.model import predict, preprocess

def test_preprocess_returns_preprocessed_feature():
    result = preprocess(5.1, 3.5, 1.4, 0.2)
    assert result == [[5.1, 3.5, 1.4, 0.2]]

def test_preprocess_with_string_returns_preprocessed_feature():
    
    result = preprocess("3.7", "8.1", 2.3, "1.5")
    assert result == [[3.7, 8.1, 2.3, 1.5]]


@pytest.mark.parametrize(
        "features",
        [
            pytest.param((3.1, 4, float("inf"), 8), id="infinite-value"),
            pytest.param((3.1, -4, 12, 8), id="negative-value"),
        ]
)
def test_preprocess_rejects_invalid_paramters(features):
     with pytest.raises(ValueError):
        preprocess(*features)

@pytest.mark.parametrize(
    "features, expected_label",
    [
        pytest.param((5.1, 3.5, 1.4, 0.2), "setosa", id="setosa"),
        pytest.param((6.0, 2.9, 4.5, 1.5), "versicolor", id="versicolor"),
        pytest.param((6.7, 3.0, 5.2, 2.3), "virginica", id="virginica"),
    ],
)
def test_predict_returns_expected_label(features, expected_label):
    assert predict(*features) == expected_label


