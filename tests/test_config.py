from classifier.config import COMPONENT_REGISTRY, LLM_CONFIG, PUBLISHER_DICT


def test_component_registry_has_required_keys():
    required = ["PRE", "TOC", "C", "BIB", "APP", "GLS", "IDX", "FIG"]
    for key in required:
        assert key in COMPONENT_REGISTRY, f"Missing component: {key}"


def test_component_registry_structure():
    for code, entry in COMPONENT_REGISTRY.items():
        assert "label" in entry, f"{code} missing label"
        assert "section" in entry, f"{code} missing section"
        assert entry["section"] in ("frontmatter", "chapter", "backmatter", "figure")


def test_llm_config_has_required_keys():
    assert "base_url" in LLM_CONFIG
    assert "api_key" in LLM_CONFIG
    assert "model" in LLM_CONFIG


def test_publisher_dict():
    assert "ANP" in PUBLISHER_DICT
