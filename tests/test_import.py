def test_import():
    import botsppo
    assert hasattr(botsppo, "FourierSeriesGenerator10")
