def test_validator_exists():
    from src.guardrails.validator import validate_response
    assert callable(validate_response)
